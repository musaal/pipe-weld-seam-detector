# the file name model.py 
import torch.nn as nn
import torch, math
# from icecream import ic
import time

# Stats shape: torch.Size([1, 4])
# Arr shape: torch.Size([1, 120, 5000])
# Target shape: torch.Size(1, 14, 4)



class PositionalEncoding(nn.Module):

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        
        
        pe = torch.zeros(1, max_len, d_model)
        
        
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        
        
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor, shape [batch_size, seq_len, embedding_dim]
        """
        # x.size(1) --> 50000  this over kill and should be chaneg 
        # self.pe is [1, max_len, d_model]. We slice it to match the sequence length of x.
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)






class Transformer(nn.Module):
    def __init__(self, input_dim, model_dim, num_heads, num_layers, dropout=0.1):
        super(Transformer, self).__init__()



        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, stride= 2),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Conv2d(32, 64, kernel_size=5, stride=2),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Conv2d(64, 128, kernel_size=5, stride=2),
            nn.LeakyReLU(negative_slope=0.01),
            nn.AdaptiveAvgPool2d((14, 4))  # (B, 128, input_dim=14, 4)
        )


        self.stats_proj = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, 32)
        )#Input [B,4] → Dense → [B,32].
        # ihave not run the model without it so no clear evidenc that this is good or bad 

        stats_feature_size = 32
        cnn_feature_size = 128 *4

        self.combined_feature_size = cnn_feature_size + stats_feature_size # 128 + 32 = 160


        self.norm_layer = nn.LayerNorm(self.combined_feature_size)


        self.pos_encoder = PositionalEncoding(d_model=self.combined_feature_size, dropout=dropout)

        self.log_var_pos = nn.Parameter(torch.zeros(1))
        self.log_var_geom = nn.Parameter(torch.zeros(1))
        #self.log_var_error  = nn.Parameter(torch.zeros(1))  # if you consider to add more error 
        

        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.combined_feature_size, # input_dim,  # the number of expected features in the input (required). used in the K V Q matrix
            nhead= num_heads,                   # the number of heads in the multihead attention models
            dropout=dropout,
            batch_first=True                    # If True, then the input and output tensors are provided as (batch, seq, feature).most important 
        )                                       # the key , query , value matrix // this is one layer of the transformer encoder

        self.transformer_encoder = nn.TransformerEncoder(
            self.encoder_layer, 
            num_layers=num_layers               # the number of sub-encoder-layers in the encoder 
        )  

        self.decoder = nn.Linear(self.combined_feature_size, 4)#It just applies a matrix multiply + bias. // Takes input [batch, in_features] and outputs [batch, out_features].

    def init_weights(self):
        initrange = 0.1    
        self.decoder.bias.data.zero_()
        self.decoder.weight.data.uniform_(-initrange, initrange) # just make the traning faster by make the value from -0.1 to 0.1  


    def _generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask
        # sz: size of the square mask matrix
        # this where the magic happens
        # the mask is a upper triangular matrix with -inf in the lower triangle and 0
        # this have not been use but you can use it insted of the cnn layer and replce the mask of size to be in [dim_wihtout_pad , 5000]

    def forward(self, src, stats, device):
        B = src.size(0)## 4 in the case of 4 batch ---->  it return to one now 
        #print(B)
        # ic(src.shape) # (B,120,5000)(0, 1 , 2)
        src = src.unsqueeze(1)# (B,1,120,5000)(0, 1 , 2   , 3) ----> torch.Size([B, 1, 120, 5000])

        cnn_out = self.cnn(src) # cnn_out.shape --> torch.Size([B, 128, 14, 4])
        #print(cnn_out.shape) ([14,B, 32,  4]) which is wrong and should have [B, 14, 128, 4]
        cnn_out = cnn_out.permute(0, 2, 1, 3) #torch.Size([14, 4, 32, 4]) and this is old -> (input_dim, B, 64, 4)
        cnn_out = cnn_out.reshape(B, 14, -1) # torch.Size([14, 4, 128]) -> match the old (14,B,32)  (14 * 1 * 32 * 4 ) // (14 * 4) = 32   have been update

   
        stats_out = self.stats_proj(stats) # torch.Size([4, 32]) (B,64) # this can in the form of (4,1,4) and i chane it to match the above code 
        stats_out = stats_out.unsqueeze(1).repeat(1, 14, 1) #torch.Size([14, 4, 32]) (14,B,32) (14,B,64)



        combined = torch.cat([cnn_out, stats_out], dim=-1)  # [14,B,132]
        #torch.Size([14, 4, 160])
        combined = self.norm_layer(combined)

        combined = self.pos_encoder(combined)

        # Transformer
        encoded = self.transformer_encoder(combined)  #torch.Size([14, 4, 160]) -> this old  [14,B,132] but got this torch.Size([14, 4, 64])

        # Predict 4 features per step
        out = self.decoder(encoded)           # [B,14,4] torch.Size([4, 14, 4])
        return out

    

