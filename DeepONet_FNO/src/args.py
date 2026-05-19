from tap import Tap


class Args(Tap):
    split_type: str = "time"
    # split_type: str = "case_id"
    load_inlet: int = 0
    seed: int = 0
    # output_dir: str = "result_case_id"
    output_dir: str = "blood/result"
    # output_dir: str = "result_test_get_case_id"
    """The directory to save the results to"""
    lr: float = 1e-3  # Initial learning rate
    lr_step_size: int = 20  # LR decays every lr_step_size epochs
    num_epochs: int = 100  # Number of epochs to train for
    eval_interval: int = 10
    """Evaluate every eval_interval epochs, and save checkpoint."""
    log_interval: int = 1  # Log training progress every log_interval batches

    loss_name: str = "nmse"
    """
    The loss function to use for training.
    Choices: ['mse', 'nmse', 'mae', 'nmae', 'CC', 'me', 'rmse', 'nrmse', 'vrmse'].
    """

    mode: str = "train_test"
    """"train" or "test" for train/test only"""
    # TODO
    model: str = "auto_deeponet_3d"
    # model: str = "fno3d"
    """
    For autoregressive modeling (`train_auto.py`), it must be one of: ['auto_ffn', 'auto_deeponet', 'auto_deeponet_3d', 'auto_deeponet_3d_multi', 'auto_edeeponet', 'auto_deeponet_cnn', 'unet', 'fno', 'fno3d', 'fno3d_cross_reality', 'fno3d_multi', 'fno3d_multi_cross_reality', 'resnet'],
    for non-autoregressive modeling (`train.py`), it must be one of: ['ffn', 'deeponet'].
    """
    in_chan: int = 4
    """Number of input channels, only applicable to autoregressive models"""
    out_chan: int = 4
    """Number of output channels, only applicable to autoregressive models"""

    # TODO
    # batch_size: int = 64
    # ECA
    batch_size: int = 32
    # batch_size: int = 16
    # ECA
    # batch_size: int = 8
    eval_batch_size: int = 1

    # Dataset hyperparamters
    # data_name: str = "blood/0.00345/LCCA/182701"
    data_name: str = "blood/time_cca.json"
    """
    One of: 'laminar_*', 'cavity_*', 'karman_*', where * is used to
    indicate the subset to use. E.g., 'laminar_prop_geo' trains
    on the subset of laminar task with varying geometry and physical
    properties.
    """
    data_dir: str = "../data"
    """The directory that contains the CFDBench."""
    norm_props: int = 1
    """Whether to normalize the physical properties."""
    norm_bc: int = 1
    """Whether to normalize the boundary conditions."""
    # CCA
    # num_rows: int = 61
    # ECA
    # num_rows: int = 73
    # ICA
    # num_rows: int = 69
    # VA
    # num_rows: int = 80
    # ALL
    num_rows: int = 80

    """Number of rows in the lattice that represents the field."""
    # CCA
    # num_cols: int = 72
    # ECA
    # num_cols: int = 120
    # ICA
    # num_cols: int = 90
    # VA
    # num_cols: int = 53
    # ALL
    num_cols: int = 120

    """Number of columns in the lattice that represents the field."""
    # CCA
    # num_depth: int = 155
    # ECA
    # num_depth: int = 161
    # ICA
    # num_depth: int = 161
    # VA
    # num_depth: int = 210
    # ALL
    num_depth: int = 210

    # for auto_deeponet_3d
    n_case_params: int = 8

    delta_time: float = 0.05
    """The time step size."""
    # CCA
    # mean: list[float] = [1589.3195626961735, -2.0512126017643565e-05, 0.0009690661395053526, 0.018240198990709278]
    # std: list[float] = [3970.1943987695176, 0.01985098426068604, 0.02535402528978098, 0.07749668146123061]
    # VA
    # mean: list[float] = [209.43812147614503, -1.7856270119189657e-05, 6.019098121376276e-05, 0.0010446438109904554]
    # std: list[float] = [1545.735856842881, 0.00952255006370898, 0.008959065491916073, 0.015441666156658694]
    # ECA
    # mean: list[float] = [116.18159565361135, -2.3734472586882066e-05, 3.974798152379171e-05, 0.0007304025123309449]
    # std: list[float] = [1114.4901668175512, 0.01096791938269583, 0.01029551183466599, 0.017185686474814638]
    # ICA
    # mean: list[float] = [288.64917022498605, -0.00011378142642062587, -0.00012797152872729813, 0.004111463896942787]
    # std: list[float] = [3017.3281606953165, 0.039176130900065484, 0.041249969716908225, 0.052009728780320764]
    # ALL
    mean: list[float] = [12310.161406228131, -0.0023156447417755164, 0.0014967569639866695, 0.11555864442781252]
    std: list[float] = [8207.194245573786, 0.15812065518026672, 0.16509186120720792, 0.2066470887822931]
    channel: int = 0

    # FFN hyperparameters
    ffn_depth: int = 8
    ffn_width: int = 100

    # DeepONet hyperparameters
    deeponet_width: int = 100
    branch_depth: int = 8
    trunk_depth: int = 8
    deeponet_out_steps: int = 20
    act_fn: str = "relu"
    act_scale_invariant: int = 1
    act_on_output: int = 0

    # Auto-FFN hyperparameters
    autoffn_depth: int = 8
    autoffn_width: int = 200

    # Auto-EDeepONet hyperparameters
    autoedeeponet_width: int = 100
    autoedeeponet_depth: int = 8
    autoedeeponet_act_fn: str = "relu"
    # autoedeeponet_act_scale_invariant: int = 1
    # autoedeeponet_act_on_output: int = 0

    # FNO hyperparameters
    fno_depth: int = 4
    fno_hidden_dim: int = 32
    fno_modes_x: int = 12
    fno_modes_y: int = 12
    fno_modes_z: int = 12

    # UNet
    unet_dim: int = 12
    unet_insert_case_params_at: str = "input"

    # ResNet hyperparameters
    resnet_depth: int = 4
    resnet_hidden_chan: int = 16
    resnet_kernel_size: int = 7
    resnet_padding: int = 3


def is_args_valid(args: Args):
    assert any(
        key in args.data_name for key in ["poiseuille", "cavity", "karman"]
    )
    assert args.batch_size > 0
    assert args.model in ["deeponet", "unet", "fno", "resnet"]
