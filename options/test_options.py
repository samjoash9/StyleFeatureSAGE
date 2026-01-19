from argparse import ArgumentParser

class TestOptions:

    def __init__(self):
        self.parser = ArgumentParser()
        self.initialize()

    def initialize(self):
        # Basic paths
        self.parser.add_argument('--dataset_type', default='fl_encode', type=str, help='Type of dataset/experiment to run')
        self.parser.add_argument('--psp_checkpoint_path', default=None, type=str, help='Path to pSp model checkpoint')
        self.parser.add_argument('--checkpoint_path', default=None, type=str, help='Path to AGE model checkpoint')
        self.parser.add_argument('--n_distribution_path', type=str, default=None, help='Path to distribution of n')
        self.parser.add_argument('--train_data_path', type=str, default=None, help='Path to directory of training set')
        self.parser.add_argument('--test_data_path', type=str, default=None, help='Path to to directory of inference inputs')
        self.parser.add_argument('--output_path', type=str, default=None, help='Path to save outputs')
        self.parser.add_argument('--class_embedding_path', type=str, default=None, help='Path to save class embeddings')
        
        # FSE-specific options
        self.parser.add_argument('--fse_checkpoint_path', default=None, type=str, 
                                help='Path to FSE model checkpoint (alternative to psp_checkpoint_path)')
        self.parser.add_argument('--fse_inverter_path', default=None, type=str,
                                help='Path to FSE inverter checkpoint (for FSEFull model)')
        self.parser.add_argument('--use_fse_full', action='store_true',
                                help='Use FSEFull model instead of FSEInverter')
        self.parser.add_argument('--apply_feature_editing', action='store_true', default=True,
                                help='Apply feature editing during inference')
        self.parser.add_argument('--feature_scale', type=float, default=0.2,
                                help='Strength of feature editing (0.0 to 1.0) - default reduced for better Ax visibility')
        
        # NEW: Amplification options (should match training options)
        self.parser.add_argument('--use_edit_amplifier', action='store_true', default=True,
                                help='Use neural network to amplify Ax edits')
        self.parser.add_argument('--amplifier_scale', type=float, default=1.2,
                                help='Base scaling for edit amplifier (1.0-3.0 recommended)')
        self.parser.add_argument('--use_adaptive_scaler', action='store_true', default=True,
                                help='Use adaptive per-sample scaling for Ax edits')
        self.parser.add_argument('--use_progressive_editor', action='store_true', default=False,
                                help='Apply Ax edits to all style layers progressively (experimental)')
        self.parser.add_argument('--ax_alpha', type=float, default=0.8,
                                help='Global scaling for Ax residual edits (0.5-2.0 recommended)')
        
        # SAGE inference parameters
        self.parser.add_argument('--test_batch_size', default=2, type=int, help='Batch size for testing and inference')
        self.parser.add_argument('--test_workers', default=2, type=int, help='Number of test/inference dataloader workers')
        
        self.parser.add_argument('--n_images', type=int, default=128, help='Number of images to generate per input')
        self.parser.add_argument('--n_similar_cates', type=int, default=20, help='Number of similar categories for local distribution')
        self.parser.add_argument('--t', type=int, default=10, help='Value of t_B (CR directions)')
        self.parser.add_argument('--A_length', default=100, type=int, help='Length of A')
        self.parser.add_argument('--alpha', default=1.0, type=float, help='SAGE editing intensity (for sampling)')
        self.parser.add_argument('--beta', default=0.000, type=float, help='Direction selection threshold in A')
        self.parser.add_argument('--resize_outputs', action='store_true', help='Whether to resize outputs to 256x256 or keep at 1024x1024')
        
        # Testing/ablation options
        self.parser.add_argument('--test_alphas', action='store_true', help='Test multiple alpha values')
        self.parser.add_argument('--alpha_range', type=float, nargs=2, default=[0.3, 1.5], help='Alpha range for testing')
        self.parser.add_argument('--alpha_steps', type=int, default=5, help='Number of alpha values to test')
        self.parser.add_argument('--test_ax_alphas', action='store_true', help='Test multiple ax_alpha values')
        self.parser.add_argument('--ax_alpha_range', type=float, nargs=2, default=[0.3, 1.5], help='Ax alpha range for testing')
        self.parser.add_argument('--ax_alpha_steps', type=int, default=5, help='Number of ax_alpha values to test')
        self.parser.add_argument('--create_grid', action='store_true', help='Create comparison grids')
        self.parser.add_argument('--max_images', type=int, default=None, help='Maximum images to process (for quick tests)')
        
        # Model configuration (for backward compatibility)
        self.parser.add_argument('--encoder_type', default='GradualStyleEncoder', type=str, help='Which encoder to use')
        self.parser.add_argument('--input_nc', default=3, type=int, help='Number of input image channels')
        self.parser.add_argument('--label_nc', default=0, type=int, help='Number of input label channels')
        self.parser.add_argument('--output_size', default=1024, type=int, help='Output size of generator')
        self.parser.add_argument('--start_from_latent_avg', action='store_true', default=True,
                                 help='Whether to add average latent vector to generate codes from encoder.')
        self.parser.add_argument('--learn_in_w', action='store_true', help='Whether to learn in w space instead of w+')
        
        # Utility
        self.parser.add_argument('--seed', type=int, default=0, help='Random seed')
        self.parser.add_argument('--compute_ns', action='store_true', help='Compute n distribution from training data')
        self.parser.add_argument('--save_inverted', action='store_true', help='Save inverted (reconstructed) images')

    def parse(self):
        opts = self.parser.parse_args()
        
        # Handle backward compatibility for model selection
        if opts.fse_checkpoint_path is not None:
            print(f"[INFO] Using FSE model with checkpoint: {opts.fse_checkpoint_path}")
            if opts.use_fse_full:
                print("[INFO] Using FSEFull model")
                if opts.fse_inverter_path:
                    print(f"[INFO] FSE Inverter path: {opts.fse_inverter_path}")
            else:
                print("[INFO] Using FSEInverter model")
            
            # Print amplification settings
            if opts.use_edit_amplifier:
                print(f"[INFO] Edit Amplifier enabled (scale={opts.amplifier_scale})")
            if opts.use_adaptive_scaler:
                print("[INFO] Adaptive Scaler enabled")
            if opts.use_progressive_editor:
                print("[INFO] Progressive Editor enabled")
            
            print(f"[INFO] Ax alpha: {opts.ax_alpha}")
            print(f"[INFO] Feature scale: {opts.feature_scale}")
            
        elif opts.psp_checkpoint_path is not None:
            print(f"[INFO] Using original PSP model with checkpoint: {opts.psp_checkpoint_path}")
        elif opts.checkpoint_path is not None:
            print(f"[INFO] Using AGE checkpoint: {opts.checkpoint_path}")
        else:
            print("[WARNING] No model checkpoint specified!")
            print("[WARNING] Please provide --checkpoint_path, --fse_checkpoint_path, or --psp_checkpoint_path")
        
        # Validate parameters
        if opts.test_alphas and opts.alpha_range[0] >= opts.alpha_range[1]:
            raise ValueError("alpha_range[0] must be less than alpha_range[1]")
        
        if opts.test_ax_alphas and opts.ax_alpha_range[0] >= opts.ax_alpha_range[1]:
            raise ValueError("ax_alpha_range[0] must be less than ax_alpha_range[1]")
        
        if opts.feature_scale > 1.0:
            print(f"[WARNING] feature_scale={opts.feature_scale} is high (>1.0), may cause artifacts")
        
        if opts.ax_alpha > 2.0:
            print(f"[WARNING] ax_alpha={opts.ax_alpha} is very high (>2.0), may cause extreme edits")
        
        return opts