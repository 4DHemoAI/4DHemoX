import os

import torch
import numpy as np
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import ReduceLROnPlateau

from loss import AutoLoss
from model import TransformerEncoder
from config import init_args
from dataset import build_dataloader
from training import train_val, test
from config import viscosities, parts, cases
from utils import load_checkpoint_for_train

if __name__ == '__main__':
    os.chdir(os.path.dirname(__file__))

    opt = init_args()

    if opt.random_seed != -1:
        np.random.seed(opt.random_seed)
        torch.manual_seed(opt.random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(opt.random_seed)

    if not os.path.exists(os.path.join(opt.output_dir)):
        os.makedirs(os.path.join(opt.output_dir))

    if opt.gpu_num == 0:
        devices = [torch.device(f"cpu")]
    else:
        if opt.gpu_num == 1:
            devices = [torch.device(f"cuda:{opt.gpu_id}")]
        else:
            devices = [torch.device(f"cuda:{opt.gpu_id + i}") for i in range(opt.gpu_num)]

    train_dataloader, val_dataloader, test_dataloader = \
        build_dataloader(base_dir=opt.base_dir, file_prefix=opt.file_prefix, frame_begin=opt.frame_begin, frame_end=opt.frame_end, frame_interval=opt.frame_interval, 
                         proportion={"train":opt.train_proportion, "test":opt.test_proportion, "val":opt.val_proportion}, 
                         batch_size=opt.batch_size, sample_num=opt.sample_num, viscosities=viscosities, parts=parts, cases=cases)

    model = TransformerEncoder(devices=devices, input_size=opt.input_dim, output_size=opt.output_dim, coords_size=4,
                        n_layers=opt.layer_num,
                        hidden_size=opt.hidden_dim,
                        filter_size=opt.filter_dim,
                        dropout_rate=opt.dropout)
    
    criterion = AutoLoss(density=opt.fluid_density, lambda_data=opt.lambda_data, lambda_physics=opt.lambda_physics)

    optimizer = torch.optim.Adam(model.parameters(), lr=opt.learning_rate)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    if opt.start_epoch_name != "":
        # 注意：这里传入的是“训练用 checkpoint”的路径（ckpt-*.pt），而不是权重-only 文件
        ckpt_path = os.path.join(opt.output_dir, opt.start_epoch_name)
        start_epoch = load_checkpoint_for_train(
            ckpt_path=ckpt_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
        )
        print(f"Resumed from {opt.start_epoch_name}, starting at epoch {start_epoch}")
    else:
        start_epoch = 0

    writer = SummaryWriter(os.path.join("logs"))

    best_epoch, best_epoch_name = train_val(epoches=opt.epoches, output_dir=opt.output_dir, 
                           train_dataloader=train_dataloader, val_dataloader=val_dataloader, test_dataloader=test_dataloader, 
                           model=model, criterion=criterion, optimizer=optimizer, 
                           device=devices[0], writer=writer, scheduler=scheduler, start_epoch=start_epoch, test_epoch_slot=opt.test_per_epochs)
    
    writer.close()

    test(dataloader=test_dataloader, model=model, device=devices[0], model_path=os.path.join(opt.output_dir, best_epoch_name), output_dir=opt.output_dir, epoch=best_epoch, is_training=False)