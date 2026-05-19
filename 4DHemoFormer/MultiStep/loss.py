import torch
import torch.nn as nn
import torch.autograd as autograd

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
    
    def stpe_loss(self, viscosity, x, y, z, t, p_truth, u_truth, v_truth, w_truth, p_pred, u_pred, v_pred, w_pred, writer, step):
        data_loss, loss_p, loss_u, loss_v, loss_w = self.stpe_data_loss(p_truth=p_truth, u_truth=u_truth, v_truth=v_truth, w_truth=w_truth, p_pred=p_pred, u_pred=u_pred, v_pred=v_pred, w_pred=w_pred)

        if self.lambda_physics != 0:
            physical_loss = self.stpe_physical_loss(viscosity, x, y, z, t, p_pred, u_pred, v_pred, w_pred)
            total_loss = self.lambda_data * data_loss + self.lambda_physics * physical_loss
        else:
            total_loss = data_loss
        
        if step is not None:
            writer.add_scalars('Data loss', {'p': loss_p.item(),'u': loss_u.item(),'v': loss_v.item(),'w': loss_w.item()}, step)
            if self.lambda_physics != 0:
                writer.add_scalars('Total loss', {'data': data_loss.item(),'physics': physical_loss.item()}, step)

        if self.lambda_physics != 0:
            return total_loss, data_loss, physical_loss
        else:
            return total_loss, data_loss
    
    def stpe_data_loss(self, p_truth, u_truth, v_truth, w_truth, p_pred, u_pred, v_pred, w_pred):
        loss_p = self.mse_loss(p_truth, p_pred)
        loss_u = self.mse_loss(u_truth, u_pred)
        loss_v = self.mse_loss(v_truth, v_pred)
        loss_w = self.mse_loss(w_truth, w_pred)

        loss = loss_p + loss_u + loss_v + loss_w
        return loss, loss_p, loss_u, loss_v, loss_w
    

    # def stpe_data_loss(self, p_truth, u_truth, v_truth, w_truth, p_pred, u_pred, v_pred, w_pred):
    #     loss_p = torch.sqrt(self.mse_loss(p_truth, p_pred))
    #     loss_u = torch.sqrt(self.mse_loss(u_truth, u_pred))
    #     loss_v = torch.sqrt(self.mse_loss(v_truth, v_pred))
    #     loss_w = torch.sqrt(self.mse_loss(w_truth, w_pred))

    #     loss = loss_p + loss_u + loss_v + loss_w
    #     return loss, loss_p, loss_u, loss_v, loss_w


    def stpe_physical_loss(self, viscosity, x, y, z, t, p_pred, u_pred, v_pred, w_pred):
        # First derivatives
        u_x = self.compute_grad(u_pred, x)
        u_y = self.compute_grad(u_pred, y)
        u_z = self.compute_grad(u_pred, z)
        u_t = self.compute_grad(u_pred, t)

        v_x = self.compute_grad(v_pred, x)
        v_y = self.compute_grad(v_pred, y)
        v_z = self.compute_grad(v_pred, z)
        v_t = self.compute_grad(v_pred, t)

        w_x = self.compute_grad(w_pred, x)
        w_y = self.compute_grad(w_pred, y)
        w_z = self.compute_grad(w_pred, z)
        w_t = self.compute_grad(w_pred, t)

        p_x = self.compute_grad(p_pred, x)
        p_y = self.compute_grad(p_pred, y)
        p_z = self.compute_grad(p_pred, z)

        # Second derivatives
        u_xx = self.compute_grad(u_x, x)
        u_yy = self.compute_grad(u_y, y)
        u_zz = self.compute_grad(u_z, z)

        v_xx = self.compute_grad(v_x, x)
        v_yy = self.compute_grad(v_y, y)
        v_zz = self.compute_grad(v_z, z)

        w_xx = self.compute_grad(w_x, x)
        w_yy = self.compute_grad(w_y, y)
        w_zz = self.compute_grad(w_z, z)

        # Residuals
        momentum_u = (u_t + u_pred * u_x + v_pred * u_y + w_pred * u_z) + (1.0 / self.density) * p_x - viscosity * (u_xx + u_yy + u_zz)
        momentum_v = (v_t + u_pred * v_x + v_pred * v_y + w_pred * v_z) + (1.0 / self.density) * p_y - viscosity * (v_xx + v_yy + v_zz)
        momentum_w = (w_t + u_pred * w_x + v_pred * w_y + w_pred * w_z) + (1.0 / self.density) * p_z - viscosity * (w_xx + w_yy + w_zz)

        continuity = u_x + v_y + w_z

        loss = self.mse_loss(momentum_u, torch.zeros_like(momentum_u)) + \
            self.mse_loss(momentum_v, torch.zeros_like(momentum_v)) + \
            self.mse_loss(momentum_w, torch.zeros_like(momentum_w)) + \
            self.mse_loss(continuity, torch.zeros_like(continuity))
        return loss