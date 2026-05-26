#!/usr/bin/env python3
"""
快速测试脚本：使用少量数据验证训练代码逻辑，避免加载全部数据
"""
import sys
import torch
from pathlib import Path

# 添加父目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from loss import AutoLoss
from non_autoregressive_model import NonAutoregressivePINN


def test_training_step():
    """测试单个训练步骤"""
    print("="*80)
    print("快速测试：验证训练代码逻辑")
    print("="*80)
    
    device = torch.device('cuda:2' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建模型
    print("\n1. 创建模型...")
    # 输入维度: 9 (初始状态) + 1 (目标时间) + 64 (时间编码) = 74
    # 输出维度: 3 (u, v, w)
    layers_list = [74, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 3]
    model = NonAutoregressivePINN(
        layers_list=layers_list,
        activation_name='Tanh',
        init_method='xavier_normal',
        last_act='Idn',
        use_norm=None,
        time_encoding_dim=64,
        time_encoding_max_steps=20
    ).to(device)
    print(f"  模型参数数量: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # 创建损失函数
    print("\n2. 创建损失函数...")
    loss_fn = AutoLoss(density=1.0, lambda_data=1.0, lambda_physics=0.1)
    
    # 创建优化器
    print("\n3. 创建优化器...")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    # 创建小的测试批次（只使用10个样本）
    print("\n4. 创建测试批次（10个样本）...")
    batch_size = 10
    x = torch.randn(batch_size, 1, device=device, requires_grad=True)
    y = torch.randn(batch_size, 1, device=device, requires_grad=True)
    z = torch.randn(batch_size, 1, device=device, requires_grad=True)
    t_init = torch.zeros(batch_size, 1, device=device)
    u_init = torch.randn(batch_size, 1, device=device)
    v_init = torch.randn(batch_size, 1, device=device)
    w_init = torch.randn(batch_size, 1, device=device)
    visc = torch.full((batch_size, 1), 0.00345, device=device)
    inlet_init = torch.randn(batch_size, 1, device=device)
    t_target = torch.ones(batch_size, 1, device=device, requires_grad=True)
    inlet_target = torch.randn(batch_size, 1, device=device)
    
    # 目标值（真实值）
    u_target = torch.randn(batch_size, 1, device=device)
    v_target = torch.randn(batch_size, 1, device=device)
    w_target = torch.randn(batch_size, 1, device=device)
    
    print(f"  输入形状检查:")
    print(f"    x: {x.shape}, requires_grad: {x.requires_grad}")
    print(f"    y: {y.shape}, requires_grad: {y.requires_grad}")
    print(f"    z: {z.shape}, requires_grad: {z.requires_grad}")
    print(f"    t_target: {t_target.shape}, requires_grad: {t_target.requires_grad}")
    
    # 前向传播
    print("\n5. 前向传播...")
    optimizer.zero_grad()
    
    try:
        u_pred, v_pred, w_pred = model(
            x, y, z, t_init, u_init, v_init, w_init, visc, inlet_init, t_target, inlet_target
        )
        
        # 模型返回的是tensor_split的结果，需要提取
        if isinstance(u_pred, (list, tuple)):
            u_pred = u_pred[0]
            v_pred = v_pred[0]
            w_pred = w_pred[0]
        
        print(f"  预测形状: u_pred={u_pred.shape}, v_pred={v_pred.shape}, w_pred={w_pred.shape}")
        
        # 计算损失
        print("\n6. 计算损失...")
        total_loss, data_loss, physics_loss = loss_fn.stpe_loss(
            viscosity=0.00345,
            x=x, y=y, z=z, t=t_target,
            u_truth=u_target, v_truth=v_target, w_truth=w_target,
            u_pred=u_pred, v_pred=v_pred, w_pred=w_pred,
            writer=None,
            step=0
        )
        
        print(f"  总损失: {total_loss.item():.6f}")
        print(f"  数据损失: {data_loss.item():.6f}")
        print(f"  物理损失: {physics_loss.item():.6f}")
        
        # 反向传播
        print("\n7. 反向传播...")
        total_loss.backward()
        
        # 检查梯度
        print("\n8. 检查梯度...")
        has_grad = False
        for name, param in model.named_parameters():
            if param.grad is not None:
                has_grad = True
                print(f"  {name}: grad shape={param.grad.shape}, grad norm={param.grad.norm().item():.6f}")
                break
        
        if has_grad:
            print("  ✓ 梯度计算成功")
        else:
            print("  ✗ 没有梯度")
            return False
        
        # 更新参数
        print("\n9. 更新参数...")
        optimizer.step()
        print("  ✓ 参数更新成功")
        
        print("\n" + "="*80)
        print("✓ 所有测试通过！代码逻辑正确。")
        print("="*80)
        return True
        
    except Exception as e:
        print(f"\n✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    success = test_training_step()
    sys.exit(0 if success else 1)
