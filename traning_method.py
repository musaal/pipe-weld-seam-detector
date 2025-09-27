import numpy as np 
import torch
import torch.nn as nn
import torch.optim as optim
from helpers import *  
from plot import *
import logging
from model import Transformer 
# from your_dataset_file import train_loader 
train_loader_ = 0 




logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s %(message)s", datefmt="[%Y-%m-%d %H:%M:%S]")
logger = logging.getLogger(__name__)


def transformer(train_loader, EPOCH, path_to_save_model, path_to_save_loss, path_to_save_predictions, device):

    train_scaler = load('arr_scaler.joblib')
    target_scaler = load('target_scaler.joblib')
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_HEADS = 8
    NUM_LAYERS = 4
    LEARNING_RATE = 1e-5
    EPOCHS = EPOCH 
    threshold = 0.0001
   
    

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

    # # LEARNING RATE SCHEDULER 
    # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    #     optimizer, 
    #     mode='min',           # Reduce LR when loss stops decreasing
    #     factor=0.5,           # Multiply LR by 0.5
    #     patience=10,          # Wait 10 epochs before reducing
    #     min_lr=1e-7          # Don't go below this LR
    # )

   
    
    #optimizer.zero_grad() # not so sure about it but 
    # Alternative scheduler option (uncomment if preferred):
    # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)  # -------> this for adjust the model learn rate 
    print("Starting training...")
    for epoch in range(EPOCHS):
        model.train() 
        epoch_loss = 0
        #i = epoch
        # this work fine with the cpu but if consider gbu it better to remove the for loop to compute  more data at once 
        optimizer.zero_grad()
        for batch_size, (stats_, arr_, target_ , file_id , idx_ ) in enumerate(train_loader):
        # for stats_, arr_, target_ , file_id , idx_ in train_loader:
            #print(target_.size(0))
            optimizer.zero_grad() 
            for i in range(target_.size(0)): 
                
                

                #print(stats.shape)
                stats = stats_[i:i+1,:] 
                # print(arr.shape)
                arr = arr_[i:i+1,:,:] 
                #print(arr.shape)
                target = target_[i:i+1,:,:] 
                idx = idx_[i] 


                stats, arr, target = stats.to(device), arr.to(device), target.to(device)


            
                #  Forward pass 
                pred = model(arr, stats, device)
                #pred = pred[j:j+1,:,:] 

                mask = (target.abs() > threshold).any(dim=-1).squeeze()
                if not mask.any():
                     continue 
                 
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


                log_var_pos = model.log_var_pos
                log_var_geom = model.log_var_geom

                # Calculate the precision (1/variance) for each loss
                precision_pos = torch.exp(-log_var_pos)
                precision_geom = torch.exp(-log_var_geom)


                loss_position = loss + loss_same_shape

                

                final_loss = loss # (precision_pos * loss_position + log_var_pos) +(precision_geom * geometry_error + log_var_geom)
                # here i have updandent the idea of the automodel adjust the loss and stay with the orginal loss which can be refine by consider more epoch 
                # and still be use but for know with 250 sample and with 100 epoch i prefae to stuck with one loss for better converge   
                # if we conisder more train sample and more epoch this can be change to all the loss    
                


                # # this is the old, where i decide how the model shold be update with diffrent loss 
                # lambda_val_1 = 0.00000001   # For dist_loss (small multiplier, since dist_loss is small)
                # lambda_val_2 = 0 # For extra_loss (slightly higher, but still not dominant)
                # lamda_losss = 0.001
                # loss_any = 0.0000001


                # final_loss = (loss + 
                #             loss_same_shape*lambda_val_1 + 
                #             same_dir_error*lambda_val_2 +
                #             geometry_error*lamda_losss+
                #             (error_lose + lose_out_line_min)*loss_any)

                
                # this  mean that the model well learn and update the loss per sample which will be very noise and not stable 
                #optimizer.zero_grad()
                # final_loss.backward()
                # torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  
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
                


               
                
            # optimizer.zero_grad()
            final_loss.backward()
            # print(model.cnn[0].weight.grad)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) # the AI said i should add this for much smother traning 
            optimizer.step()
                    

        avg_loss = epoch_loss / len(train_loader)
        # scheduler.step(avg_loss) 

        avg_loss = avg_loss 
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {avg_loss:.4f}")#,loss:{loss} , extra_loss: {extra_loss} dist_loss: {dist_loss} same_dir_error:{same_dir_error}")




        log_loss(avg_loss, path_to_save_loss, train=True)
    torch.save(model.state_dict(), path_to_save_model + f"best_train_{epoch}.pth")
    torch.save(optimizer.state_dict(), path_to_save_model + f"optimizer_{epoch}.pth")
    best_model = f"best_train_{epoch}.pth"
    print("Training finished! 🎉")
    plot_loss(path_to_save_loss, train=True)
    return best_model






























# import numpy as np 
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from helpers import *  
# from plot import *
# import logging
# from model import Transformer # Assuming your model is in model.py
# # from your_dataset_file import train_loader # Make sure you import your dataloader
# train_loader_ = 0 




# logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s %(message)s", datefmt="[%Y-%m-%d %H:%M:%S]")
# logger = logging.getLogger(__name__)


# def transformer(train_loader, EPOCH, path_to_save_model, path_to_save_loss, path_to_save_predictions, device):

#     train_scaler = load('arr_scaler.joblib')
#     target_scaler = load('target_scaler.joblib')
#     # 1. Define device and hyperparameters
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     NUM_HEADS = 4 #8
#     NUM_LAYERS = 2
#     LEARNING_RATE = 1e-5
#     EPOCHS = EPOCH # Increased for more meaningful training
#     threshold = 0.0001
#     patience = 5
#     # 2. Instantiate the model with hyperparameters

#     best_model = ''
#     model = Transformer(input_dim = 160 , model_dim = 160 , num_heads=NUM_HEADS, num_layers=NUM_LAYERS).to(device)

#     # 3. Define optimizer and loss function
#     optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
#     criterion = nn.MSELoss()

#     # 4. LEARNING RATE SCHEDULER (Option 3)
#     scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
#         optimizer, 
#         mode='min',           # Reduce LR when loss stops decreasing
#         factor=0.5,           # Multiply LR by 0.5
#         patience=10,          # Wait 10 epochs before reducing
#         min_lr=1e-7          # Don't go below this LR
#     )

   
    
#     optimizer.zero_grad() # not so sure about it but lets see 
#     # Alternative scheduler option (uncomment if preferred):
#     # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
#     print("Starting training...")
#     for epoch in range(EPOCHS):
#         model.train() # Set the model to training mode
#         epoch_loss = 0
#         #i = epoch
        
#         for batch_size, (stats_, arr_, target_ , file_id , idx_ ) in enumerate(train_loader):
#         # for stats_, arr_, target_ , file_id , idx_ in train_loader:
#             #print(target_.size(0))
#             for i in range(target_.size(0)): 
                    
#                 #print(stats.shape)
#                 stats = stats_[i:i+1,:] 
#                 # print(arr.shape)
#                 arr = arr_[i:i+1,:,:] 
#                 #print(arr.shape)
#                 target = target_[i:i+1,:,:] 



#                 stats, arr, target = stats.to(device), arr.to(device), target.to(device)


            
#                 # 4. Forward pass (make sure your forward method is `forward(self, src, stats)`)
#                 pred = model(arr, stats, device)
#                 #pred = pred[j:j+1,:,:] 

#                 mask = (target.abs() > threshold).any(dim=-1).squeeze()
#                 target_same_shape =  target[0, mask]
#                 pred_same_shape = pred[0, mask]

#                 loss_same_shape = (criterion(pred_same_shape, target_same_shape) * mask).sum() / mask.sum().clamp(min=1)

#                 loss = criterion(pred, target)

#                 # target=  target[0, mask]
#                 # pred = pred[0, mask]

#                 pred_list = pred[0, mask].detach().cpu().numpy()   # for the full lenght data 14  ---> pred.detach().cpu().numpy()
#                 pred_list_loss = pred_list.reshape(-1, 4)

#                 all_theta = []
#                 for i in range(pred_list_loss.shape[0]):
#                     theta = (pred_list_loss[i,1] - pred_list_loss[i,0])/((pred_list_loss[i,3] - pred_list_loss[i,2]) + + 1e-6)
                    
#                     all_theta.append(theta.item())


#                 all_theta = torch.tensor(all_theta, dtype=torch.float32, device=device)
#                 same_dir_error = torch.abs(all_theta).sum() - all_theta.sum()


#                 # for the same d 
#                 dist = []
#                 for i in range(pred_list_loss.shape[0]):
#                     space = (pred_list_loss[i,1] - pred_list_loss[i,0])
                    
#                     dist.append(space.item())
#                 dist = torch.tensor(dist, dtype=torch.float32, device=device)

#                 if len(dist) > 1:
#                     dist_loss = torch.std(dist)
#                 else:
#                     dist_loss = torch.tensor(0.0, device=device, requires_grad=True)
#                 # this for the most part is wrong and need to modify to be aginst the target 



#                 # extra_loss = list(filter(lambda x: x != 0, all_theta))
#                 # extra_loss = np.array(extra_loss).std().item()
#                 #extra_loss = torch.std(all_theta[all_theta != 0]) if (all_theta != 0).any() else torch.tensor(0.0, device=device)
#                 if len(all_theta) > 1:
#                     extra_loss = torch.std(all_theta)
#                 else:
#                     extra_loss = torch.tensor(0.0, device=device, requires_grad=True)

#                 # 5. Backward pass and optimization
#                 lambda_val_1 = 0   # For dist_loss (small multiplier, since dist_loss is small)
#                 lambda_val_2 = 0.000001  # For extra_loss (slightly higher, but still not dominant)
#                 lambda_val_3 = 0.00001  # For same_dir_error (slightly higher to penalize directionality)
#                 lamda_losss = 0.01
                


#                 final_loss = (loss*lamda_losss + 
#                             extra_loss*lambda_val_2 + 
#                             dist_loss*lambda_val_1 + 
#                             same_dir_error*lambda_val_3 +
#                             loss_same_shape)

                
#                 # this on mean that the model well learn and update the lsoe per sample which will be very noise and not stable 
#                 # optimizer.zero_grad()
#                 # final_loss.backward()
#                 # torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) # the AI said i should add this for much smother traning 
#                 # optimizer.step()
                
#                 epoch_loss += final_loss.item()

#                 # if final_loss < epoch_loss:
#                 #     ss
#                 arrscaled_np = arr.cpu().numpy()

#                 target=  target[0, mask]
#                 targetinfo_scaled_np = target.cpu().numpy()

#                 arrunscaled_flat = train_scaler.inverse_transform(arrscaled_np.reshape(-1, 1))
#                 arrunscaled = arrunscaled_flat.reshape(arrscaled_np.shape)

#                 targetunscaled_2d = target_scaler.inverse_transform(targetinfo_scaled_np.reshape(-1, 4))
#                 targetinfo_unscaled = targetunscaled_2d.reshape(targetinfo_scaled_np.shape)

    
#                 pred__out = target_scaler.inverse_transform(pred_list_loss)
                
                
#                 plot_training(batch_size, epoch, path_to_save_predictions, arrunscaled, targetinfo_unscaled, pred__out, file_id, idx_)
                

#             optimizer.zero_grad()
#             final_loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) # the AI said i should add this for much smother traning 
#             optimizer.step()
                    

#         avg_loss = epoch_loss / len(train_loader)

#         #print(avg_loss)
#         #print(avg_loss.shape)
#         avg_loss = avg_loss 
#         print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {avg_loss:.4f}")#,loss:{loss} , extra_loss: {extra_loss} dist_loss: {dist_loss} same_dir_error:{same_dir_error}")

#         scheduler.step(avg_loss) 

#         # Print validation loss
#         #print(f"Epoch [{epoch+1}/{EPOCHS}], Validation Loss: {val_loss / len(arr):.4f}")


#         # torch.save(model.state_dict(), path_to_save_model + f"best_train_{epoch}.pth")
#         # torch.save(optimizer.state_dict(), path_to_save_model + f"optimizer_{epoch}.pth")
#         # best_model = f"best_train_{epoch}.pth"


#         #logger.info(f"Epoch: {epoch}, Training loss: {train_loss}")


        




        

#         # if avg_loss < best_loss:
#         #     best_loss = avg_loss
#         #     no_improvement_epochs = 0
#         # else:
#         #     no_improvement_epochs += 1

#         # # If training does not improve, retry or apply data augmentation
#         # if no_improvement_epochs >= patience:
#         #     print(f"Training did not improve for {patience} epochs. Retrying with data augmentation or hyperparameter adjustment...")
            
#         #     # Apply data augmentation here if necessary
#         #     # You can add random transformations to your dataset like noise addition, flipping, rotation, etc.
#         #     # For example, if using PyTorch's `transforms`, you can augment data like this:
#         #     # transform = transforms.Compose([
#         #     #     transforms.RandomRotation(10),
#         #     #     transforms.RandomHorizontalFlip(),
#         #     # ])
            
#         #     # Alternatively, reset optimizer or adjust hyperparameters
#         #     # optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE * 0.5)  # Reduce learning rate if needed

#         #     # Reset the counter to retry with a new strategy
#         #     no_improvement_epochs = 0


#         # noise_stddev = 0.01  # Standard deviation of noise
#         # noise = torch.randn_like(arr) * noise_stddev   
#         # augmented_data = arr + noise

#         log_loss(avg_loss, path_to_save_loss, train=True)
#     torch.save(model.state_dict(), path_to_save_model + f"best_train_{epoch}.pth")
#     torch.save(optimizer.state_dict(), path_to_save_model + f"optimizer_{epoch}.pth")
#     best_model = f"best_train_{epoch}.pth"
#     print("Training finished! 🎉")
#     plot_loss(path_to_save_loss, train=True)
#     return best_model
















