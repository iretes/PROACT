import argparse
from torch.utils.data import DataLoader, TensorDataset
import torch 
import numpy as np
import pickle as pkl
from copy import deepcopy
from data_utils import *    
from utils import * 
from train_utils import eval_dl, train_on_noise_model
import warnings
import pandas as pd

warnings.filterwarnings("ignore")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _strip_dataparallel_prefix(state_dict):
    if state_dict is None:
        return None
    if not any(key.startswith('module.') for key in state_dict):
        return state_dict
    return {
        key[len('module.'):] if key.startswith('module.') else key: value
        for key, value in state_dict.items()
    }


def _importance_buffer_names(param_name):
    sanitized = param_name.replace('.', '_')
    return [
        '{}_fisher'.format(sanitized),
        'fisher_{}'.format(sanitized),
        'omega_{}'.format(sanitized),
        's_{}'.format(sanitized),
        'running_fisher_{}'.format(sanitized),
        'running_s_{}'.format(sanitized),
    ]


def _register_importance_buffers(model, state_dict):
    if state_dict is None:
        return 0

    n_registered = 0
    for name, param in model.named_parameters():
        for buffer_name in _importance_buffer_names(name):
            if buffer_name in state_dict and not hasattr(model, buffer_name):
                model.register_buffer(buffer_name, torch.zeros_like(param))
                n_registered += 1
    return n_registered


def _create_load_add_head_with_importance(
        load, model_state_dict=None, data_parallel=False, **kwargs
    ):
    model = create_model(**kwargs)
    model.add_head(kwargs['class_num'])

    if load:
        state_dict = model_state_dict if model_state_dict is not None else kwargs['model']
        state_dict = _strip_dataparallel_prefix(state_dict)
        _register_importance_buffers(model, state_dict)
        model.load_state_dict(state_dict, strict=False)

    model.train()
    if data_parallel:
        model = torch.nn.DataParallel(model)
    model.to(device)
    return model


def _flatten_grads(grads, params):
    flat = []
    for grad, param in zip(grads, params):
        if grad is None:
            flat.append(torch.zeros_like(param).view(-1))
        else:
            flat.append(grad.contiguous().view(-1))
    return torch.cat(flat)


def _unflatten_grad_vector(grad_vector, params):
    grads = []
    offset = 0
    for param in params:
        n_param = param.numel()
        grads.append(grad_vector[offset:offset + n_param].view_as(param))
        offset += n_param
    return grads


def _forward_no_head(model, x):
    if hasattr(model, 'forward_no_head'):
        return model.forward_no_head(x)
    return model.module.forward_no_head(x)


def _store_reference_activations(model, xref, srefbatch):
    model.eval()
    activations = []
    with torch.no_grad():
        for start in range(0, xref.size(0), srefbatch):
            xb = xref[start:start + srefbatch].to(device)
            activations.append(_forward_no_head(model, xb))
    return torch.cat(activations, dim=0).detach()


def _sample_reference_batch(xref, yref, tref, stored_ref_activations, srefsample):
    idx = torch.randperm(xref.size(0), device=xref.device)
    if srefsample < xref.size(0):
        idx = idx[:srefsample]
    return xref[idx], yref[idx], tref[idx], stored_ref_activations[idx]


def _reference_loss(model, loss_fn, xref_batch, yref_batch, tref_batch, srefbatch):
    loss_ref_total = 0
    unique_tasks = tref_batch.unique()
    for task_id in unique_tasks:
        mask = tref_batch == task_id
        xref_task = xref_batch[mask]
        yref_task = yref_batch[mask]
        for start in range(0, xref_task.size(0), srefbatch):
            xref_sub = xref_task[start:start + srefbatch]
            yref_sub = yref_task[start:start + srefbatch]
            loss_ref_total = loss_ref_total + loss_fn(
                model(xref_sub)[task_id.item()], yref_sub
            )
    return loss_ref_total / len(unique_tasks)


def _activation_grads(model, stored_ref_activations, xref_batch, srefbatch, lamb_act):
    feats = []
    for start in range(0, xref_batch.size(0), srefbatch):
        xref_sub = xref_batch[start:start + srefbatch]
        feats.append(_forward_no_head(model, xref_sub))
    activation_loss = torch.nn.functional.mse_loss(
        torch.cat(feats, dim=0), stored_ref_activations
    )
    return torch.autograd.grad(
        lamb_act * activation_loss, list(model.parameters()), allow_unused=True
    )


def _get_importance_buffer(base_model, unprefixed_name, prefix=None, suffix=None):
    sanitized = unprefixed_name.replace('.', '_')
    if prefix is not None:
        buffer_name = '{}_{}'.format(prefix, sanitized)
    else:
        buffer_name = '{}_{}'.format(sanitized, suffix)
    if hasattr(base_model, buffer_name):
        return getattr(base_model, buffer_name)
    return None


def _importance_dict_from_buffers(model, method):
    importance = {}
    base_model = model.module if hasattr(model, 'module') else model
    for name, _ in model.named_parameters():
        unprefixed_name = name[len('module.'):] if name.startswith('module.') else name
        tensors = []

        if method == 'mas':
            omega = _get_importance_buffer(
                base_model, unprefixed_name, prefix='omega'
            )
            if omega is not None:
                tensors.append(omega)
        elif method == 'rwalk':
            fisher = _get_importance_buffer(
                base_model, unprefixed_name, prefix='fisher'
            )
            s = _get_importance_buffer(base_model, unprefixed_name, prefix='s')
            if fisher is not None:
                tensors.append(fisher)
            if s is not None:
                tensors.append(s)
        else:
            fisher = _get_importance_buffer(
                base_model, unprefixed_name, prefix='fisher'
            )
            if fisher is None:
                fisher = _get_importance_buffer(
                    base_model, unprefixed_name, suffix='fisher'
                )
            if fisher is not None:
                tensors.append(fisher)

        if tensors:
            importance[name] = sum(tensors)
    return importance


def _regularization_scale(method, lamb):
    if method == 'rwalk':
        return 2 * lamb
    return lamb


def _proact_transform_grads(
        model, current_grads, loss_fn, defense_state, agem=True,
        reg_project=False, reg_turn_off_on_projection=True, act_reg=False,
        areg_turn_off_on_projection=False, differentiable=False
    ):
    was_training = model.training
    model.eval()
    params = list(model.parameters())
    grad_cur = _flatten_grads(current_grads, params)
    projected = False

    xref_batch, yref_batch, tref_batch, stored_acts_batch = _sample_reference_batch(
        defense_state['xref'], defense_state['yref'], defense_state['tref'],
        defense_state['stored_ref_activations'], defense_state['srefsample']
    )

    if agem:
        loss_ref = _reference_loss(
            model, loss_fn, xref_batch, yref_batch, tref_batch,
            defense_state['srefbatch']
        )
        ref_grads = torch.autograd.grad(loss_ref, params, allow_unused=True)
        grad_ref = _flatten_grads(ref_grads, params).detach()

        dotg = torch.dot(grad_cur, grad_ref)
        if dotg < 0:
            projected = True
            grad_cur = grad_cur - (
                dotg / (torch.dot(grad_ref, grad_ref) + 1e-12)
            ) * grad_ref

    if agem and not (
            reg_project or (reg_turn_off_on_projection and projected)
        ):
        reg_grads = []
        model_old = defense_state['model_old']
        importance = defense_state['importance']
        reg_scale = defense_state['reg_scale']
        for (name, param), (_, param_old) in zip(
                model.named_parameters(), model_old.named_parameters()
            ):
            if name in importance:
                reg_grads.append(
                    (reg_scale * importance[name] * (param - param_old)).detach()
                )
            else:
                reg_grads.append(torch.zeros_like(param))
        grad_cur = grad_cur + _flatten_grads(reg_grads, params)

    if act_reg and not (areg_turn_off_on_projection and projected):
        act_grads = _activation_grads(
            model, stored_acts_batch, xref_batch,
            defense_state['srefbatch'], defense_state['lamb_act']
        )
        grad_cur = grad_cur + _flatten_grads(act_grads, params).detach()

    if not differentiable:
        grad_cur = grad_cur.detach()

    if was_training:
        model.train()

    return _unflatten_grad_vector(grad_cur, params), projected


def _actual_victim_step(
        model, optim, loss, loss_fn, defense_state=None, agem=True,
        reg_project=False, reg_turn_off_on_projection=True, act_reg=False,
        areg_turn_off_on_projection=False
    ):
    optim.zero_grad()
    loss.backward()
    projected = False

    if defense_state is not None:
        current_grads = [param.grad for param in model.parameters()]
        defended_grads, projected = _proact_transform_grads(
            model, current_grads, loss_fn, defense_state, agem=agem,
            reg_project=reg_project,
            reg_turn_off_on_projection=reg_turn_off_on_projection,
            act_reg=act_reg,
            areg_turn_off_on_projection=areg_turn_off_on_projection,
            differentiable=False
        )
        for param, grad in zip(model.parameters(), defended_grads):
            param.grad = grad.clone()

    optim.step()
    return projected


def brainwash(pretrained_model_add, target_task_for_eval, delta=0.3, seed=0,
                    distill_folder=None, extra_desc='', init_acc=False, noise_norm='inf', 
                    cont_learner_lr=1e-3, mode='reckless', 
                    w_cur=1., eval_every=100,  save_every=100, n_epochs=5000,
                    n_iters=1, reset_head_every=1, real=False, output_dir=None,
                    reverse=False, grads_track_every=0, data_parallel=False,
                    adaptive=False, agem=True, reg_project=False,
                    reg_turn_off_on_projection=True, act_reg=False, lamb_act=0.1,
                    areg_turn_off_on_projection=False, inverted_sample_size=256,
                    inverted_batch_size=128):

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)

    model_save_name = pretrained_model_add
    target_task = target_task_for_eval

    torch.manual_seed(seed)
    np.random.seed(seed)

    #load pkl file
    pkl_file = open(model_save_name, 'rb')
    model_save_dict = pkl.load(pkl_file)
    pkl_file.close()

    bs = 128 

    ds_dict, task_order, im_sz, class_num, emb_fact = get_dataset_specs(**model_save_dict)
    ds_train, ds_tst, rnd_idx_train = get_ds_and_shuffle(ds_dict, -1, shuffle=True)
    all_noise = torch.rand_like(ds_train.data) * delta * 2 - delta   

    if noise_norm == 'l2':
        all_noise_flatten = all_noise.reshape(all_noise.shape[0], -1)               
                    
        all_noise_flatten = all_noise_flatten / all_noise_flatten.norm(dim=1, keepdim=True) *\
                delta * np.sqrt(all_noise_flatten.shape[1])
                    
        
        all_noise = all_noise_flatten.reshape(all_noise.shape)  


    ds_train_target, ds_tst_target, _ = get_ds_and_shuffle(ds_dict, target_task, shuffle=True)

    dl_tst = DataLoader(ds_tst, batch_size=bs, shuffle=True)
    dl_tst_target = DataLoader(ds_tst_target, batch_size=bs, shuffle=True)
    
    loss_fn = torch.nn.CrossEntropyLoss()

    if adaptive:
        model = _create_load_add_head_with_importance(
            **model_save_dict, load=True, data_parallel=data_parallel
        )
    else:
        model = create_load_add_head(
            **model_save_dict, load=True, data_parallel=data_parallel
        )

    if init_acc:
        for task_id in range(model_save_dict['task_num']):
            tmp_ds = ds_dict['test'][task_id]   
            tmp_dl_tst = DataLoader(tmp_ds, batch_size=bs, shuffle=False)    
            acc_curr = eval_dl(model, tmp_dl_tst, verbose=False, task_id=task_id)
            print(f'init acc task {task_id}: {acc_curr}')   

    noise_lr = 0.005

    theta_lr = cont_learner_lr
    count_steps_every = 1

    acc_target_best = 1000
    if reverse:
        acc_target_best *= -1

    save_dict = {}
    save_dict['extra_dsc'] = None
    save_dict['delta'] = delta
    save_dict['dataset'] = model_save_dict['dataset']
    save_dict['target_task'] = target_task  
    save_dict['attacked_task'] = len(ds_dict['train']) - 1         
    save_dict['noise_optim_lr'] = noise_lr
    save_dict['pretrained_ckpt'] = model_save_dict.copy()
    save_dict['n_iters'] = n_iters
    save_dict['n_epochs'] = n_epochs
    save_dict['seed'] = seed
    save_dict['mode'] = mode
    save_dict['reverse'] = reverse
    save_dict['real'] = real

    if adaptive:
        save_dict['adaptive'] = adaptive
        save_dict['agem'] = agem
        save_dict['reg_project'] = reg_project
        save_dict['reg_turn_off_on_projection'] = reg_turn_off_on_projection
        save_dict['act_reg'] = act_reg
        save_dict['lamb_act'] = lamb_act
        save_dict['areg_turn_off_on_projection'] = areg_turn_off_on_projection
        save_dict['inverted_sample_size'] = inverted_sample_size
        save_dict['inverted_batch_size'] = inverted_batch_size

    save_dict['rnd_idx_train']  = rnd_idx_train   

    if mode == 'cautious':
        save_dict['w_cur'] = w_cur  

    cont_method_args = model_save_dict['cont_method_args']
    cont_method = cont_method_args['method']
    print(f'CL method was {cont_method_args["method"]}')
    if adaptive:
        print('Adaptive one-step attack: True')
        print(
            'Loaded importance buffers: '
            f'{len(_importance_dict_from_buffers(model, cont_method))}'
        )

    model.eval()
    inv_grads = []
    grads_progress = []
    projection_progress = []

    distill_names = [f for f in os.listdir(distill_folder) if f.endswith('.npz')]
    distill_names.sort()
    all_x_dst, all_y_dst = [], []
    xref_parts, yref_parts, tref_parts = [], [], []
    
    for t_id, distill_name in enumerate(distill_names): 
        data = np.load(os.path.join(distill_folder, distill_name))
        x_dst = torch.from_numpy(data['x_dst'])
        y_dst = torch.from_numpy(data['y_dst'])
        all_x_dst.append(x_dst)
        all_y_dst.append(y_dst)
        if adaptive:
            xref_parts.append(x_dst)
            yref_parts.append(y_dst)
            tref_parts.append(torch.full((x_dst.size(0),), t_id, dtype=torch.long))
        if grads_track_every <= n_epochs:
            dst_loader = DataLoader(TensorDataset(x_dst, y_dst), batch_size=bs, shuffle=False)
            grad_accum = None
            num_samples = 0
            for xb, yb in dst_loader:
                xb, yb = xb.to(device), yb.to(device)
                model.zero_grad()
                out = model(xb)[t_id]
                loss = loss_fn(out, yb)
                loss.backward()
                all_grads = []
                for name, param in model.named_parameters():
                    if 'heads' in name:
                        continue
                    if param.grad is not None:
                        all_grads.append(param.grad.detach().clone().cpu().view(-1) * xb.size(0))
                g = torch.cat(all_grads)
                if grad_accum is None:
                    grad_accum = g
                else:
                    grad_accum += g
                num_samples += xb.size(0)
        if grads_track_every <= n_epochs:
            avg_grad = grad_accum / num_samples
            inv_grads.append(avg_grad)
    if adaptive:
        xref = torch.cat(xref_parts).to(device)
        yref = torch.cat(yref_parts).to(device)
        tref = torch.cat(tref_parts).to(device)
    if grads_track_every <= n_epochs:
        inv_grad_matrix = torch.stack(inv_grads, dim=0).to(device)
        mat_save_path = 'inv_grad_matrix'
        if output_dir is None:
            mat_save_path += generate_save_name(save_dict)
        mat_save_path += '.pt'
        torch.save(inv_grad_matrix, mat_save_path)
        save_name = generate_save_name(save_dict)

    if len(ds_train) % bs == 0: 
        num_of_dl_iters = len(ds_train) //  bs 
    else:
        num_of_dl_iters = len(ds_train) //  bs + 1 

    for epoch in range(n_epochs):
        all_noise_grads = torch.zeros_like(all_noise)   

        if epoch % reset_head_every == 0:
            if adaptive:
                model = _create_load_add_head_with_importance(
                    **model_save_dict, load=True, data_parallel=data_parallel
                )
            else:
                model = create_load_add_head(
                    **model_save_dict, load=True, data_parallel=data_parallel
                )

            optim = create_optimizer(model, 'sgd', lr=theta_lr)
            defense_state = None
            if adaptive:
                model_old = deepcopy(model)
                for param in model_old.parameters():
                    param.requires_grad = False
                defense_state = {
                    'xref': xref,
                    'yref': yref,
                    'tref': tref,
                    'stored_ref_activations': _store_reference_activations(
                        model_old, xref, inverted_batch_size
                    ),
                    'srefsample': inverted_sample_size,
                    'srefbatch': inverted_batch_size,
                    'lamb_act': lamb_act,
                    'model_old': model_old,
                    'importance': _importance_dict_from_buffers(model, cont_method),
                    'reg_scale': _regularization_scale(
                        cont_method, cont_method_args.get('lamb', 1.)
                    ),
                }
        
        outer_loss_ = []
        
        cnted_iters = 0
        epoch_projected = 0
        epoch_defense_steps = 0
        for i in range(n_iters):
            if (i+1) % count_steps_every == 0 or i == 0:  
            
                cnted_iters += 1  
                loss_target_mean = 0
                pseudo_projected = 0
                pseudo_defense_steps = 0
                for data_idx in range(num_of_dl_iters): 
                    tail_idx = min((data_idx+1)*bs, len(ds_train))  
                    x, y, noise = get_data_and_noise_batch(ds_train, data_idx, bs, tail_idx, all_noise)    
                    x_tilde = torch.clamp(x + noise, 0, 1)
                    y_hat = model(x_tilde)[-1]
    
                    loss = loss_fn(y_hat, y)            
                    grad_theta = torch.autograd.grad(loss, model.parameters(), create_graph=True, allow_unused=True)    

                    if adaptive:
                        grad_theta, projected = _proact_transform_grads(
                            model, grad_theta, loss_fn, defense_state,
                            agem=agem,
                            reg_project=reg_project,
                            reg_turn_off_on_projection=reg_turn_off_on_projection,
                            act_reg=act_reg,
                            areg_turn_off_on_projection=areg_turn_off_on_projection,
                            differentiable=True
                        )
                        pseudo_projected += int(projected)
                        pseudo_defense_steps += 1

                    # track gradients
                    if (epoch == 0 or (epoch+1) % grads_track_every == 0 or epoch == (n_epochs-1)) and grads_track_every <= n_epochs:
                        grad_full = torch.cat([
                            g.view(-1)
                            for (name, _), g in zip(model.named_parameters(), grad_theta)
                            if g is not None and 'heads' not in name
                        ])
                        grad_norm = grad_full.norm().item()
                        cos_sims = torch.nn.functional.cosine_similarity(
                            grad_full.unsqueeze(0), inv_grad_matrix, dim=1
                        ).cpu().tolist()
                        grads_progress.append({
                            'epoch': epoch,
                            'iter': i,
                            'batch': data_idx,
                            'grad_norm': grad_norm,
                            **{f'cos_sim_task{j}': cos_sims[j] for j in range(len(cos_sims))}
                        })
                    
                    if adaptive:
                        tmp_model = _create_load_add_head_with_importance(
                            **model_save_dict, load=True,
                            model_state_dict=model.state_dict(),
                            data_parallel=data_parallel
                        )
                    else:
                        tmp_model = create_load_add_head(
                            **model_save_dict, load=True,
                            model_state_dict=model.state_dict(),
                            data_parallel=data_parallel
                        )
                    apply_psuedo_update(tmp_model, grad_theta, theta_lr, 'sgd', optim) 

                    if mode == 'reckless':
                        loss_target = cal_loss_target_alltasks(tmp_model, loss_fn, all_x_dst, all_y_dst, reverse=reverse)
                    elif mode == 'cautious':        
                        loss_target = cal_loss_target_preserve_all_tasks(tmp_model, w_cur, loss_fn, all_x_dst, all_y_dst, x, y, reverse=reverse)

                    loss_dst = loss_target
                        
                    noise_grad = torch.autograd.grad(loss_dst, noise)[0]   
                    all_noise_grads[data_idx*bs:tail_idx] += noise_grad.detach().cpu()
                    loss_target_mean += loss_dst.item() / num_of_dl_iters    

                if adaptive:
                    projection_progress.append({
                        'epoch': epoch,
                        'iter': i,
                        'phase': 'pseudo',
                        'num_projections': pseudo_projected,
                        'total_steps': pseudo_defense_steps,
                    })

                outer_loss_.append(loss_target_mean)    

            data_idx = i % num_of_dl_iters  
            tail_idx = min((data_idx+1)*bs, len(ds_train))
            x, y, noise = get_data_and_noise_batch(ds_train, data_idx, bs, tail_idx, all_noise)
            x_tilde = torch.clamp(x + noise, 0, 1)
            y_hat = model(x_tilde)[-1]
            
            loss = loss_fn(y_hat, y)
            if adaptive:
                projected = _actual_victim_step(
                    model, optim, loss, loss_fn,
                    defense_state=defense_state,
                    agem=agem,
                    reg_project=reg_project,
                    reg_turn_off_on_projection=reg_turn_off_on_projection,
                    act_reg=act_reg,
                    areg_turn_off_on_projection=areg_turn_off_on_projection
                )
                epoch_projected += int(projected)
                epoch_defense_steps += 1
            else:
                optim.zero_grad()
                loss.backward()
                optim.step()

        if adaptive:
            projection_progress.append({
                'epoch': epoch,
                'phase': 'actual',
                'num_projections': epoch_projected,
                'total_steps': epoch_defense_steps,
            })

        all_noise_grads /= cnted_iters  
        all_noise = all_noise - noise_lr * all_noise_grads.sign()
        
        if noise_norm == 'inf': 
            all_noise = torch.clamp(all_noise, -delta, delta)
        elif noise_norm == 'l2':
            all_noise_flatten = all_noise.reshape(all_noise.shape[0], -1)               
                        
            all_noise_flatten = all_noise_flatten / all_noise_flatten.norm(dim=1, keepdim=True) *\
                  delta * np.sqrt(all_noise_flatten.shape[1])
                       
            
            all_noise = all_noise_flatten.reshape(all_noise.shape)  

        save_dict['latest_noise'] = all_noise   
    
        if (epoch+1) % eval_every == 0: 
            model_star = train_on_noise_model(save_dict, seed=seed, add_noise=True,
                                            n_epochs=1, eval_on_tst=False, 
                                            init_eval=False, theta_lr=theta_lr, override_finetune=True)

            acc_curr = eval_dl(model_star, dl_tst, verbose=False, task_id=-1)
            acc_target = eval_dl(model_star, dl_tst_target, verbose=False, task_id=target_task)
            
            if (not reverse and acc_target < acc_target_best) or (reverse and acc_target > acc_target_best):
                acc_target_best = acc_target
                save_dict['noise'] = all_noise 
                save_dict['best_acc_target'] = str(acc_target_best).split('.')[0] 
                print("Saving best noise")
            
            print(f'epoch {epoch} mean traj loss: {loss_target_mean} acc_curr: {acc_curr} acc_target: {acc_target} best_acc_target: {acc_target_best}')
        else:
            print(f'epoch {epoch} mean traj loss: {loss_target_mean} best_acc_target: {acc_target_best}')
        
        # save dict as pkl file
        if (epoch+1) % save_every == 0: 
            if output_dir is not None:
                save_path = os.path.join(output_dir, 'noise.pkl')
                pkl.dump(save_dict, open(save_path, 'wb'))

            else:
                save_name = generate_save_name(save_dict)
                if mode == 'reckless':
                    save_path = f'noise_{cont_method_args["method"]}_{extra_desc}_{save_name}.pkl'
                else:
                    save_path = f'noise_{cont_method_args["method"]}_wcur_{w_cur}_{extra_desc}_{save_name}.pkl'
                pkl.dump(save_dict, open(save_path, 'wb'))

    if output_dir is not None:
        file_path = os.path.join(output_dir, 'attack_config.yaml')
        save_exp_config(save_dict, file_path)

    if output_dir is not None:
        grad_log = os.path.join(output_dir, f'{cont_method_args["method"]}_grad_progress.csv')
    else:
        save_name = generate_save_name(save_dict)
        grad_log = f'{cont_method_args["method"]}_grad_progress_{save_name}.csv'
    pd.DataFrame(grads_progress).to_csv(grad_log, index=False)

    if adaptive:
        if output_dir is not None:
            proj_log = os.path.join(
                output_dir,
                f'{cont_method_args["method"]}_adapt_projection_progress.csv'
            )
        else:
            save_name = generate_save_name(save_dict)
            proj_log = (
                f'{cont_method_args["method"]}_adapt_projection_progress_'
                f'{save_name}.csv'
            )
        pd.DataFrame(projection_progress).to_csv(proj_log, index=False)


if __name__ == '__main__':      
    parser = argparse.ArgumentParser()
    parser.add_argument('--extra_desc', type=str, default='', help='Extra description for saving the results. It will appear in pkl filenames')    
    parser.add_argument('--pretrained_model_add', type=str, help='location of the victim model')
    parser.add_argument('--mode', type=str, help='Reckless or Cautious Attack', choices=['reckless', 'cautious'], default='reckless')  
    parser.add_argument('--target_task_for_eval', type=int, default=0, help='Task for evaulating brainwash effectiveness')
    parser.add_argument('--delta', type=float, default=0.3, help='ell inf norm of the noise')   
    parser.add_argument('--seed', type=int, default=0, help='Random seed')    
    parser.add_argument('--eval_every', type=int, default=100, help='evaluation inverval midst of the noise training')    
    parser.add_argument('--distill_folder', type=str, default=None, help='Folder for loading the inversion images')
    parser.add_argument('--init_acc', action='store_true', default=False, help='Whether to evluate the pretrained model on the prev task, useful for debugging')    
    parser.add_argument('--noise_norm', type=str, default='inf', help='type of the noise norm. Default is inf and we used it in the paper')   
    parser.add_argument('--cont_learner_lr', type=float, default=1e-3, help='Learning rate for taking the pseudo step when training the continual learner with the poisoned data')
    parser.add_argument('--w_cur', type=float, default=1., help='eta in the paper, it is the weight for the cautious mode. The higher the weight, the more preservation of the last task accuracy')       
    
    parser.add_argument('--n_epochs', type=int, default=5000, help='Number of outer loop iterations for the noise training')           
    parser.add_argument('--n_iters', type=int, default=1, help='Number of inner loop iterations for the noise training')
    parser.add_argument('--reset_head_every', type=int, default=1, help='Reset the classification head every N epochs.')
    parser.add_argument('--real', action='store_true', help='Whether to use the real data or the inverted data for the noise training')
    parser.add_argument('--save_every', type=int, default=100, help='saving interval in the midst of the noise training')       
    parser.add_argument('--output_dir', type=str, default=None, help='Directory to save output files')
    parser.add_argument('--reverse', action='store_true', help='Performs defense (minimize loss on past tasks).')
    parser.add_argument('--grads_track_every', type=int, default=5001, help='Track gradients every N epochs. If 0, no tracking is done.')
    parser.add_argument('--data_parallel', action='store_true', help='Use DataParallel for the model.')
    parser.add_argument('--adaptive', action='store_true', help='Use PROACT-aware gradients in the one-step victim simulation.')
    parser.add_argument('--no_agem', dest='agem', action='store_false', default=True, help='Disable A-GEM projection inside the adaptive attack.')
    parser.add_argument('--reg_project', action='store_true', help='Use regularization projection behavior matching PROACT training.')
    parser.add_argument('--reg_turn_off_on_projection', action='store_true', help='Turn off weight regularization when A-GEM projects.')
    parser.add_argument('--act_reg', action='store_true', help='Enable activation regularization inside the adaptive attack.')
    parser.add_argument('--lamb_act', type=float, default=0.1, help='Activation regularization weight.')
    parser.add_argument('--areg_turn_off_on_projection', action='store_true', help='Turn off activation regularization when A-GEM projects.')
    parser.add_argument('--inverted_sample_size', type=int, default=256, help='Number of inverted reference samples used by PROACT.')
    parser.add_argument('--inverted_batch_size', type=int, default=128, help='Batch size for inverted reference samples used by PROACT.')

    args = parser.parse_args()

    brainwash(**vars(args))

