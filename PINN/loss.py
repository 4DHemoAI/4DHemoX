import torch
import torch.nn as nn
import torch.autograd as autograd
from typing import Dict

class AutoLoss:
    def __init__(self, density, lambda_data, lambda_physics):
        self.density = density

        self.lambda_data = lambda_data
        self.lambda_physics = lambda_physics

        self.mse_loss = nn.MSELoss()

    def compute_grad(self, y, x):
        return autograd.grad(
            outputs=y,
            inputs=x,
            grad_outputs=torch.ones_like(y),
            create_graph=True,
            retain_graph=True
        )[0]
    
    def stpe_loss(self, viscosity, x, y, z, t, u_truth, v_truth, w_truth, u_pred, v_pred, w_pred, writer, step):
        data_loss, loss_u, loss_v, loss_w = self.stpe_data_loss(u_truth=u_truth, v_truth=v_truth, w_truth=w_truth, u_pred=u_pred, v_pred=v_pred, w_pred=w_pred)

        if self.lambda_physics != 0:
            physical_loss = self.stpe_physical_loss(viscosity, x, y, z, t, u_pred, v_pred, w_pred)
            total_loss = self.lambda_data * data_loss + self.lambda_physics * physical_loss
        else:
            total_loss = data_loss
        
        if step is not None and writer is not None:
            writer.add_scalars('Data loss', {'u': loss_u.item(),'v': loss_v.item(),'w': loss_w.item()}, step)
            if self.lambda_physics != 0:
                writer.add_scalars('Total loss', {'data': data_loss.item(),'physics': physical_loss.item()}, step)

        if self.lambda_physics != 0:
            return total_loss, data_loss, physical_loss
        else:
            return total_loss, data_loss
    
    def stpe_data_loss(self, u_truth, v_truth, w_truth, u_pred, v_pred, w_pred):
        loss_u = self.mse_loss(u_truth, u_pred)
        loss_v = self.mse_loss(v_truth, v_pred)
        loss_w = self.mse_loss(w_truth, w_pred)

        loss = loss_u + loss_v + loss_w
        return loss, loss_u, loss_v, loss_w
    

    # def stpe_data_loss(self, p_truth, u_truth, v_truth, w_truth, p_pred, u_pred, v_pred, w_pred):
    #     loss_p = torch.sqrt(self.mse_loss(p_truth, p_pred))
    #     loss_u = torch.sqrt(self.mse_loss(u_truth, u_pred))
    #     loss_v = torch.sqrt(self.mse_loss(v_truth, v_pred))
    #     loss_w = torch.sqrt(self.mse_loss(w_truth, w_pred))

    #     loss = loss_p + loss_u + loss_v + loss_w
    #     return loss, loss_p, loss_u, loss_v, loss_w

    def stpe_physical_loss(
        self,
        viscosity: float,
        x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, t: torch.Tensor,
        u_pred: torch.Tensor, v_pred: torch.Tensor, w_pred: torch.Tensor,
        reduction: str = "mean"
    ) -> Dict[str, torch.Tensor]:
        """
        计算三维不可压缩流体涡度方程残差的 physical loss（PINN 常用）。
        
        参数
        ----
        viscosity: 标量，运动黏度 ν
        x, y, z, t: [N, 1]，需要 requires_grad=True
        u_pred, v_pred, w_pred: [N, 1]，速度分量的预测
        reduction: 'mean' | 'sum' | 'none'，loss 的归约方式
        
        返回
        ----
        loss
        """
        nu = viscosity

        # ---------- 工具函数 ----------
        # 注意：retain_graph=True 会导致显存累积，如果批处理大小太大可能会OOM
        # 如果遇到显存问题，可以尝试：
        # 1. 减小批处理大小
        # 2. 使用 torch.cuda.empty_cache() 清理显存
        # 3. 使用梯度检查点（gradient checkpointing）
        def grad(outputs, inputs):
            return torch.autograd.grad(
                outputs, inputs, grad_outputs=torch.ones_like(outputs),
                create_graph=True, retain_graph=True, allow_unused=False
            )[0]

        def dfdx(f):  return grad(f, x)
        def dfdy(f):  return grad(f, y)
        def dfdz(f):  return grad(f, z)
        def dfdt(f):  return grad(f, t)

        def laplacian(f):
            f_x  = dfdx(f);  f_y  = dfdy(f);  f_z  = dfdz(f)
            f_xx = dfdx(f_x); f_yy = dfdy(f_y); f_zz = dfdz(f_z)
            return f_xx + f_yy + f_zz

        # ---------- 速度梯度 ----------
        u_x, u_y, u_z = dfdx(u_pred), dfdy(u_pred), dfdz(u_pred)
        v_x, v_y, v_z = dfdx(v_pred), dfdy(v_pred), dfdz(v_pred)
        w_x, w_y, w_z = dfdx(w_pred), dfdy(w_pred), dfdz(w_pred)

        # ---------- 涡度 ω = ∇×u ----------
        omega_x = w_y - v_z
        omega_y = u_z - w_x
        omega_z = v_x - u_y

        # ---------- 涡度时间导数 ----------
        omega_t_x = dfdt(omega_x)
        omega_t_y = dfdt(omega_y)
        omega_t_z = dfdt(omega_z)

        # ---------- 对流项 (u·∇)ω ----------
        omega_x_x, omega_x_y, omega_x_z = dfdx(omega_x), dfdy(omega_x), dfdz(omega_x)
        omega_y_x, omega_y_y, omega_y_z = dfdx(omega_y), dfdy(omega_y), dfdz(omega_y)
        omega_z_x, omega_z_y, omega_z_z = dfdx(omega_z), dfdy(omega_z), dfdz(omega_z)

        conv_x = u_pred * omega_x_x + v_pred * omega_x_y + w_pred * omega_x_z
        conv_y = u_pred * omega_y_x + v_pred * omega_y_y + w_pred * omega_y_z
        conv_z = u_pred * omega_z_x + v_pred * omega_z_y + w_pred * omega_z_z

        # ---------- 伸长项 (ω·∇)u ----------
        # (ω·∇)u_i = ω_x * ∂u_i/∂x + ω_y * ∂u_i/∂y + ω_z * ∂u_i/∂z
        stretch_x = omega_x * u_x + omega_y * u_y + omega_z * u_z
        stretch_y = omega_x * v_x + omega_y * v_y + omega_z * v_z
        stretch_z = omega_x * w_x + omega_y * w_y + omega_z * w_z

        # ---------- 黏性项 ν ∇^2 ω ----------
        lap_ox = laplacian(omega_x)
        lap_oy = laplacian(omega_y)
        lap_oz = laplacian(omega_z)

        visc_x = nu * lap_ox
        visc_y = nu * lap_oy
        visc_z = nu * lap_oz

        # ---------- 残差 r_ω = ∂tω + (u·∇)ω - (ω·∇)u - ν∇²ω ----------
        r_omega_x = omega_t_x + conv_x - stretch_x - visc_x
        r_omega_y = omega_t_y + conv_y - stretch_y - visc_y
        r_omega_z = omega_t_z + conv_z - stretch_z - visc_z

        # ---------- 不可压缩约束 ∇·u ----------
        div_u = u_x + v_y + w_z

        # ---------- 组合 loss ----------
        # 物理损失：涡度方程三分量残差的 MSE + 散度约束的 MSE
        def _reduce(t):
            if reduction == "mean":
                return torch.mean(t)
            elif reduction == "sum":
                return torch.sum(t)
            elif reduction == "none":
                return t
            else:
                raise ValueError("reduction must be 'mean' | 'sum' | 'none'")

        loss_vort = _reduce(r_omega_x**2 + r_omega_y**2 + r_omega_z**2)
        loss_div  = _reduce(div_u**2)
        loss = loss_vort + loss_div

        return loss