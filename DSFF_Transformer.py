import torch
import time
import numpy as np
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from Train import train
from network_peparation import CNN_Single_Kernel, CNN_TWO_Kernel,CNN_Three_Kernel, CNN_Four_Kernel
from network_peparation import LSTM_NEW,MCNN_LSTM,LSTM_ATT, MCLA_NEW,MCLA,DSFF_Transformer,abstudy
from args_parameters import get_datafile_args,get_model1_args
import pandas as pd


def re_inputdata(filename):
    data = pd.read_csv(filename, delimiter="\t", header=None)
    data = np.array(data)
    data = data.astype('float32')
    data = torch.from_numpy(data)
    return data



#####训练文件夹位置
train_folder = '/home/hxf/data/paper_data/3/train_dataset'
#####训练文件夹位置
file_folder = '90_ud'

file_args = get_datafile_args()


# 读入数据，x和y
train_datax = re_inputdata(f'{train_folder}/{file_folder}/train/train_x.txt')
train_datay = re_inputdata(f'{train_folder}/{file_folder}/train/train_y.txt')

# 对x数据二维转三维
train_datax = train_datax.reshape(train_datax.size(0),file_args.data_window_size,-1)

# x取USD和UAD即前两个属性,y取后两个，默认为前4个，后四个
# train_datax = train_datax[:,:,0:4]
# train_datay = train_datay[:,2:4]

# 固定学习种子
random_seed = 1234

# 输入数据val
val_datax = re_inputdata(f'{train_folder}/{file_folder}/train/val_x.txt')
val_datax = val_datax.reshape(val_datax.size(0),file_args.data_window_size,-1)
val_datay = re_inputdata(f'{train_folder}/{file_folder}/train/val_y.txt')

# x取USD和UAD即前4个属性,y取后两个，默认为前4个，后四个
# val_datax = val_datax[:,:,0:4]
# val_datay = val_datay[:,2:4]

# 输入模型参数
args_model1 = get_model1_args() #CNN-LSTM-ATT,3个CNN取特征
# args_model1.cnn_in_channels = 4
# args_model1.cnn_out_channels = 4  #CNN输出默认值为8，修改为4试试


args_model1.cnn_in_channels = 8   #输入8个特征
args_model1.cnn_out_channels = 4  #CNN输出默认值为8，修改为4试试
args_model1.att_output_size = 4   #输出为4


# 实例化模型cnn模型
start_time = time.time()
# C3LA_model= CNN_Single_Kernel(args_model1)
# result_folder = 'CNN_Single_Kernel'
# C3LA_model= CNN_TWO_Kernel(args_model1)
# result_folder = 'CNN_TWO_Kernel'
# C3LA_model= CNN_Three_Kernel(args_model1)
# result_folder = 'CNN_Three_Kernel'
# C3LA_model= CNN_Four_Kernel(args_model1)
# result_folder = 'CNN_Four_Kernel'


#实例化模型LSTM模型
# args_model1.lstm_inputsize = 8 #LSTM
# C3LA_model= LSTM_NEW(args_model1) #LSTM
# result_folder = 'LSTM_NEW'

# 实例化交叉注意力机制,看cnn的输出和lstm的输出那个大，就取值feat_dim为那个
args_model1.lstm_inputsize = 8 #这个参数一定要改，输入特征个数
args_model1.att_num_heads =2
C3LA_model= DSFF_Transformer(args_model1,feat_dim=20)
result_folder = 'Mcnn_Cross_Attention'

# #实例化模型abstudy模型 去掉feature module
# C3LA_model= abstudy(args_model1,feat_dim=8)
# result_folder = 'Mcnn_Cross_Attention_ab'

#实例化模型abstudy模型 去掉 attention module
# args_model1.lstm_inputsize = 8 #这个参数一定要改，输入特征个数
# args_model1.att_num_heads =2
# C3LA_model= abstudy(args_model1,feat_dim=16)
# result_folder = 'Mcnn_Cross_Attention_ab'



criterion1 = nn.MSELoss(reduction='none')#均方误差损失（Mean Squared Error, MSE）
criterion2 = nn.L1Loss(reduction='none')#平均绝对误差损失（Mean Absolute Error, MAE）

optimizer = torch.optim.AdamW(C3LA_model.parameters(), lr=0.01,weight_decay=0.001)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.9)

# 训练模型
# 创建一个加载数据的加载器dd
train_dataset = TensorDataset(train_datax, train_datay)
val_dataset = TensorDataset(val_datax, val_datay)



epchos = 1000
batch_size = 2048*5
train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,generator=torch.Generator().manual_seed(random_seed))
val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True,generator=torch.Generator().manual_seed(random_seed))

#训练模型
train_loss,val_loss,MAE_loss,MSE_loss = train(C3LA_model, criterion1, criterion2, epchos, optimizer,train_dataloader,val_dataloader,scheduler)
#时间成本
end_time = time.time()
timecost = np.array(end_time - start_time).reshape(1)
print(f"运行时间: {timecost}秒")
#误差记录
train_loss = np.array(train_loss)
val_loss = np.array(val_loss)
# MAE_loss = np.array(MAE_loss).reshape(1)
# MSE_loss = np.array(MSE_loss).reshape(1)

MAE_loss = np.array(MAE_loss).reshape(-1,4)
MSE_loss = np.array(MSE_loss).reshape(-1,4)
#文件保存
train_result_folder =f'{train_folder}/{file_folder}/train_result//{result_folder}'
np.savetxt(f'{train_result_folder}/train_loss.txt', train_loss, fmt='%20.10f')
np.savetxt(f'{train_result_folder}/val_loss.txt', val_loss, fmt='%20.10f')
np.savetxt(f'{train_result_folder}/MAE_loss.txt', MAE_loss, fmt='%20.10f')
np.savetxt(f'{train_result_folder}/MSE_loss.txt', MSE_loss, fmt='%20.10f')
np.savetxt(f'{train_result_folder}/TimeCost.txt', timecost, fmt='%20.10f')

train_x_no = np.linspace(1, epchos, epchos)

fig1 = plt.figure()
plt.plot(train_x_no, train_loss, color='red',  label='train')
plt.plot(train_x_no, val_loss, color='blue',   label='val')
plt.legend()
plt.show()
