import numpy as np 
import torch
import torch.nn as nn
import torch.optim as optim
from helpers import *  
from plot import *
import logging
from model import Transformer # Assuming your model is in model.py
# from your_dataset_file import train_loader # Make sure you import your dataloader
train_loader_ = 0 




logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s %(message)s", datefmt="[%Y-%m-%d %H:%M:%S]")
logger = logging.getLogger(__name__)


def transformer(train_loader, EPOCH, path_to_save_model, path_to_save_loss, path_to_save_predictions, device):

    train_scaler = load('arr_scaler.joblib')
    target_scaler = load('target_scaler.joblib')
    # 1. Define device and hyperparameters
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_HEADS = 8
    NUM_LAYERS = 4
    LEARNING_RATE = 1e-5
    EPOCHS = EPOCH # Increased for more meaningful training
    threshold = 0.0001
    patience = 5
    # 2. Instantiate the model with hyperparameters

    best_model = ''
    model = Transformer(input_dim = 160 , model_dim = 160 , num_heads=NUM_HEADS, num_layers=NUM_LAYERS).to(device)

    # 3. Define optimizer and loss function
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()
    criterion_geometry = nn.CosineEmbeddingLoss()
    # nn.MSELoss the worse lose so far 
    # nn.CosineEmbeddingLoss 
    # nn.BCELoss  
    # nn.CrossEntropyLoss 
    # nn.SmoothL1Loss 
    # nn.L1Loss

    # 4. LEARNING RATE SCHEDULER (Option 3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min',           # Reduce LR when loss stops decreasing
        factor=0.5,           # Multiply LR by 0.5
        patience=10,          # Wait 10 epochs before reducing
        min_lr=1e-7          # Don't go below this LR
    )

   
    
    optimizer.zero_grad() # not so sure about it but lets see 
    # Alternative scheduler option (uncomment if preferred):
    # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
    print("Starting training...")
    for epoch in range(EPOCHS):
        model.train() # Set the model to training mode
        epoch_loss = 0
        #i = epoch
        
        for batch_size, (stats_, arr_, target_ , file_id , idx_ ) in enumerate(train_loader):
        # for stats_, arr_, target_ , file_id , idx_ in train_loader:
            #print(target_.size(0))
            for i in range(target_.size(0)): 
                    
                #print(stats.shape)
                stats = stats_[i:i+1,:] 
                # print(arr.shape)
                arr = arr_[i:i+1,:,:] 
                #print(arr.shape)
                target = target_[i:i+1,:,:] 
                idx = idx_[i] 


                stats, arr, target = stats.to(device), arr.to(device), target.to(device)


            
                # 4. Forward pass (make sure your forward method is `forward(self, src, stats)`)
                pred = model(arr, stats, device)
                #pred = pred[j:j+1,:,:] 

                mask = (target.abs() > threshold).any(dim=-1).squeeze()
                target_same_shape =  target[0, mask]
                pred_same_shape = pred[0, mask]


                pred_list = pred_same_shape.detach().cpu().numpy()
                pred_list_loss = pred_list.reshape(-1, 4)                
                # lose_out_line_max = torch.abs(pred_list_loss.max() - 5000)
                

                loss_same_shape = (criterion(pred_same_shape, target_same_shape) * mask).sum() / mask.sum().clamp(min=1)

                loss = criterion(pred, target )

                # target=  target[0, mask]
                # pred = pred[0, mask]

                error_target , _  , same_dir_target , error_for_target_start , error_for_target_end ,error_for_target_orientstart = F_error(target , idx)
                error_pre , same_dir_error ,lose_idx_ , error_for_pred_start , error_for_pred_end ,error_for_pred_orientstart = F_error(pred,idx)

                target_len_errors_tensor = torch.stack(same_dir_target).squeeze()
                pred_len_errors_tensor = torch.stack(lose_idx_).squeeze()
                error_lose = torch.mean(torch.abs(target_len_errors_tensor - pred_len_errors_tensor))

                error_start = torch.mean(torch.abs(error_for_target_start - error_for_pred_start ))
                error_end = torch.mean(torch.abs(error_for_target_end - error_for_pred_end ))
                error_orientstart = torch.mean(torch.abs(error_for_target_orientstart - error_for_pred_orientstart ))

                lose_out_line_min = error_orientstart + error_end + error_start

                geometry_error = criterion_geometry(error_pre , error_target, torch.tensor(1) )


                

                # 5. Backward pass and optimization
                lambda_val_1 = 0.00000001   # For dist_loss (small multiplier, since dist_loss is small)
                lambda_val_2 = 0.0000001 # For extra_loss (slightly higher, but still not dominant)
                lamda_losss = 0.001
                loss_any = 0.0000001


                final_loss = (loss + 
                            loss_same_shape*lambda_val_1 + 
                            same_dir_error*lambda_val_2 +
                            geometry_error*lamda_losss+
                            (error_lose + lose_out_line_min)*loss_any)

                
                # this on mean that the model well learn and update the lsoe per sample which will be very noise and not stable 
                # optimizer.zero_grad()
                # final_loss.backward()
                # torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) # the AI said i should add this for much smother traning 
                # optimizer.step()
                
                epoch_loss += final_loss.item()

                # if final_loss < epoch_loss:
                #     ss
                arrscaled_np = arr.cpu().numpy()

                target=  target[0, mask]
                targetinfo_scaled_np = target.cpu().numpy()

                arrunscaled_flat = train_scaler.inverse_transform(arrscaled_np.reshape(-1, 1))
                arrunscaled = arrunscaled_flat.reshape(arrscaled_np.shape)

                targetunscaled_2d = target_scaler.inverse_transform(targetinfo_scaled_np.reshape(-1, 4))
                targetinfo_unscaled = targetunscaled_2d.reshape(targetinfo_scaled_np.shape)

    
                pred__out = target_scaler.inverse_transform(pred_list_loss)
                
                
                plot_training(batch_size, epoch, path_to_save_predictions, arrunscaled, targetinfo_unscaled, pred__out, file_id, idx_)
                


               
                # print(targetinfo_unscaled)
                # print("-"*40)
                # print(pred__out)
                # print("-"*40)
            optimizer.zero_grad()
            final_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) # the AI said i should add this for much smother traning 
            optimizer.step()
                    

        avg_loss = epoch_loss / len(train_loader)
        scheduler.step(avg_loss) 
        #print(avg_loss)
        #print(avg_loss.shape)
        avg_loss = avg_loss 
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {avg_loss:.4f}")#,loss:{loss} , extra_loss: {extra_loss} dist_loss: {dist_loss} same_dir_error:{same_dir_error}")




        log_loss(avg_loss, path_to_save_loss, train=True)
    torch.save(model.state_dict(), path_to_save_model + f"best_train_{epoch}.pth")
    torch.save(optimizer.state_dict(), path_to_save_model + f"optimizer_{epoch}.pth")
    best_model = f"best_train_{epoch}.pth"
    print("Training finished! 🎉")
    plot_loss(path_to_save_loss, train=True)
    return best_model




'''
# Example to add inside your Dataset's __init__
from torchvision import transforms

self.augmentations = transforms.Compose([
    transforms.ToPILImage(), # Convert tensor to PIL Image for transforms
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ToTensor() # Convert back to tensor
])

# Then in __getitem__, apply it to your image tensor
# arr_augmented = self.augmentations(arr)








  Here is a summary of my findings:

  Critical Issues


   1. Data Leakage in `DataLoaders.py`:
       * Problem: The scalers (arr_scaler, stats_scaler, target_scaler) are fitted on the entire dataset at once within the loading class's __init__ method. If you were to
         create a validation or test set, this practice would "leak" information from your test/validation data into your training process. Your model's performance would be
         unrealistically optimistic, and it would not generalize well to new, unseen data.
       * Recommendation: You should split your data into training and validation sets before doing any fitting. The scalers should be fitted only on the training data and then
         saved. The same fitted scalers should then be used to transform both the training and validation/test data.


   2. No Validation Loop in `traning_method.py`:
       * Problem: The training process runs for a fixed number of epochs without ever evaluating the model on a separate validation set. This means you have no way to:
           * Monitor for overfitting (when the model performs well on training data but poorly on new data).
           * Save the best model (e.g., the one with the lowest validation loss), as best_model is just overwritten each epoch.
       * Recommendation: Implement a validation loop after each training epoch. Use a validation DataLoader (with data that the model has not been trained on) to calculate
         validation loss. Save the model only when the validation loss improves.


   3. Inefficient and Buggy Loss Calculation in `traning_method.py`:
       * Problem: The calculation of your custom loss components (same_dir_error, dist_loss, extra_loss) involves converting PyTorch tensors to NumPy arrays
         (.detach().cpu().numpy()), looping over them in Python, and then converting the results back to tensors. This is a major performance bottleneck as it prevents GPU
         acceleration and introduces unnecessary CPU-GPU synchronization.
       * Recommendation: Rewrite these calculations using pure PyTorch tensor operations to make them significantly faster and more efficient.


   4. Hardcoded for Batch Size of 1 (`yes.py` & `traning_method.py`):
       * Problem: The DataLoader is configured with batch_size=1, and the code in traning_method.py is hardcoded to handle this (e.g., target = target[0, mask]). Training with
         a batch size of 1 is very inefficient and can lead to unstable gradients.
       * Recommendation: The code should be refactored to handle arbitrary batch sizes. This will allow you to increase the batch size for faster and more stable training.


   5. Buggy Model Initialization in `traning_method.py`:
       * Problem: The model is instantiated with Transformer(input_dim = 0 , model_dim = 0, ...). Setting dimensions to 0 is almost certainly a bug and will likely cause the
         model to fail or have incorrect layer sizes.
       * Recommendation: The input_dim and model_dim should be set to appropriate values based on your data's features and the model's architecture.


   6. Scope Bug in `plot.py`:
       * Problem: The plot_prediction function uses target_scaler and arr_scaler without them being defined in its scope (the module-level load is commented out). This will
         raise a NameError when the function is called.
       * Recommendation: Pass the scalers as arguments to the function or load them inside it.

  Minor Issues


   * Inefficient Padding in `preprocessing.py`: The BC_add function uses a while loop and repeated np.concatenate to pad arrays. A more direct approach using np.tile would be
     much more efficient.
   * Redundant Code: DataLoaders.py and preprocessing.py contain large, commented-out blocks of old code that should be removed to improve readability.
   * Plotting Every Epoch: In traning_method.py, plot_training is called every epoch, which can significantly slow down training. It's better to plot only every N epochs or at
     the end of training.
   * Hardcoded Parameters: Many parameters (like learning rate, model dimensions, and paths) are hardcoded across the files, making the code less flexible. It's better to
     define them in a central place or pass them as arguments.


  I can proceed with fixing these issues for you, starting with the most critical ones. Would you like me to begin?
'''