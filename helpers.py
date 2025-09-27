import os, shutil
import torch


# save train or validation loss
def log_loss(loss_val : float, path_to_save_loss : str, train : bool = True):
    if train:
        file_name = "train_loss.txt"
    else:
        file_name = "val_loss.txt"

    path_to_file = path_to_save_loss+file_name
    os.makedirs(os.path.dirname(path_to_file), exist_ok=True)
    with open(path_to_file, "a") as f:
        f.write(str(loss_val)+"\n")
        f.close()

# Exponential Moving Average, https://en.wikipedia.org/wiki/Moving_average
def EMA(values, alpha=0.9):
    ema_values = [values[0]]
    for idx, item in enumerate(values[1:]):
        ema_values.append(alpha*item + (1-alpha)*ema_values[idx])
    return ema_values

# Remove all files from previous executions and re-run the model.
def clean_directory():

    if os.path.exists('save_loss'):
        shutil.rmtree('save_loss')
    if os.path.exists('save_model'): 
        shutil.rmtree('save_model')
    if os.path.exists('save_predictions'): 
        shutil.rmtree('save_predictions')
    if os.path.exists('save_out'): 
        shutil.rmtree('save_out')
    os.mkdir("save_loss")
    os.mkdir("save_model")
    os.mkdir("save_predictions")
    os.mkdir("save_out")




# def F_error(data, len_idx ,device = "cpu"):

    
        
#     pred_list = data.detach().cpu().numpy()   # for the full lenght data 14  ---> pred.detach().cpu().numpy()
#     pred_list_loss = pred_list.reshape(-1, 4)




#     all_theta = []
#     for i in range(pred_list_loss.shape[0]):
#         theta = (pred_list_loss[i,1] - pred_list_loss[i,0])/((pred_list_loss[i,3] - pred_list_loss[i,2]) + 1e-6)
        
#         all_theta.append(theta.item())


#     all_theta = torch.tensor(all_theta, dtype=torch.float32, device=device)
#     same_dir_error = torch.abs(all_theta).sum() - all_theta.sum()


#     # for the same d 
#     dist = []
#     for i in range(pred_list_loss.shape[0]):
#         space = (pred_list_loss[i,1] - pred_list_loss[i,0])
        
#         dist.append(space.item())
#     dist = torch.tensor(dist, dtype=torch.float32, device=device)


#     for k in range(pred_list_loss.shape[0]):
#         error_len =  torch.abs(len_idx - pred_list_loss[i,3])

#     return  all_theta , same_dir_error ,error_len

def F_error(data_tensor, len_idx_tensor):
    """
    Calculates geometry-based errors using vectorized PyTorch operations.
    'data_tensor' is the (B, S, 4) tensor of predictions or targets.
    'len_idx_tensor' is the (B,) tensor of original lengths.
    """
    # Ensure data is on the correct device
    device = data_tensor.device
    
    # Reshape for easier calculation. This is a view, so it's efficient.
    # Shape becomes (Batch * Segments, 4)
    data_flat = data_tensor.reshape(-1, 4)

    # --- Vectorized Theta Calculation ---
    numerator = data_flat[:, 1] - data_flat[:, 0]
    denominator = (data_flat[:, 3] - data_flat[:, 2]) + 1e-6 # Add epsilon for stability
    all_theta = numerator / denominator

    # --- Vectorized Same Direction Error ---
    same_dir_error = torch.abs(all_theta).sum() - all_theta.sum()
    
    error_for_out_shape = []
    for k in range(data_flat.shape[0]):
        error_len =  torch.abs(len_idx_tensor - data_flat[k,3])
        error_for_out_shape.append(error_len)

    error_for_out_shape_start = data_flat[:,:1]
    error_for_out_shape_end =  data_flat[:,1:2]

    error_for_out_shape_orientstart = data_flat[:,2:3]
    
    return all_theta, same_dir_error, error_for_out_shape , error_for_out_shape_start , error_for_out_shape_end ,error_for_out_shape_orientstart



