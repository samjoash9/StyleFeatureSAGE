"""
Inference script for AGEWithFSE (SAGE + StyleFeatureEditor)
Supports variable amplification and testing different edit strengths
"""
import os
from tqdm import tqdm
import numpy as np
import sys
from argparse import Namespace, ArgumentParser
import random
from PIL import Image

import torch
import torch.nn.functional as F

sys.path.append(".")
sys.path.append("..")

from configs import data_configs
from utils.common import tensor2im
from models.age_with_fse import AGEWithFSE


def parse_args():
    parser = ArgumentParser()
    parser.add_argument('--checkpoint_path', type=str, required=True, help='Path to AGEWithFSE checkpoint')
    parser.add_argument('--test_data_path', type=str, required=True, help='Path to test images')
    parser.add_argument('--class_embedding_path', type=str, required=True, help='Path to class embeddings')
    parser.add_argument('--n_distribution_path', type=str, required=True, help='Path to n distribution')
    parser.add_argument('--train_data_path', type=str, default=None, help='Path to training data (for computing ns)')
    parser.add_argument('--output_path', type=str, required=True, help='Output directory')
    
    # Generation parameters
    parser.add_argument('--n_images', type=int, default=5, help='Number of images to generate per input')
    parser.add_argument('--alpha', type=float, default=1.0, help='Edit strength (SAGE alpha)')
    parser.add_argument('--ax_alpha', type=float, default=0.8, help='Ax residual strength (our amplification)')
    parser.add_argument('--feature_scale', type=float, default=0.2, help='FSE feature editing scale')
    parser.add_argument('--amplifier_scale', type=float, default=1.2, help='Edit amplifier scale')
    parser.add_argument('--n_similar_cates', type=int, default=30, help='Number of similar categories for local distribution')
    parser.add_argument('--t', type=int, default=10, help='Number of CR directions')
    parser.add_argument('--beta', type=float, default=0.005, help='Threshold for masking directions')
    
    # Ablation testing
    parser.add_argument('--test_alphas', action='store_true', help='Test multiple alpha values')
    parser.add_argument('--alpha_range', type=float, nargs=2, default=[0.3, 1.5], help='Alpha range for testing')
    parser.add_argument('--alpha_steps', type=int, default=5, help='Number of alpha values to test')
    
    parser.add_argument('--compute_ns', action='store_true', help='Compute n distribution first')
    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    
    return parser.parse_args()


def get_ns(net, transform, class_embeddings, train_data_path, n_distribution_path):
    """Compute n distribution from training data"""
    print("[INFO] Computing n distribution from training data...")
    samples = os.listdir(train_data_path)
    ns_cate = {}
    
    for s in tqdm(samples):
        cate = s.split('_')[0]
        if cate not in ns_cate.keys():
            ns_cate[cate] = []
        
        ce = class_embeddings[cate].cuda()
        from_im = Image.open(os.path.join(train_data_path, s))
        from_im = from_im.convert('RGB')
        from_im = transform(from_im)
        
        with torch.no_grad():
            # Get latents using FSE encoder
            outputs = net.get_code(from_im.unsqueeze(0).to("cuda").float(), ce.unsqueeze(0))
            ocodes = outputs['ocodes']
            dw = ocodes[0, :6] - ce[:6]
            
            # Solve for n: A @ n = dw
            n = torch.linalg.lstsq(net.ax.A, dw).solution
            ns_cate[cate].append(n)
    
    os.makedirs(n_distribution_path, exist_ok=True)
    torch.save(ns_cate, os.path.join(n_distribution_path, 'ns.pt'))
    print(f"[INFO] Saved n distribution to {os.path.join(n_distribution_path, 'ns.pt')}")


def torchOrth(A, r=10):
    """Compute orthogonal basis using SVD"""
    u, s, v = torch.svd(A)
    return v.T[:r]


def calc_statis(codes):
    """Calculate statistics (mean, cov) from codes"""
    codes = torch.stack(codes).permute(1, 0, 2).cpu().numpy()
    mean = np.mean(codes, axis=1)
    mean_abs = np.mean(np.abs(codes), axis=1)
    cov = []
    for i in range(codes.shape[0]):
        cov.append(np.cov(codes[i].T))
    return {'mean': mean, 'mean_abs': mean_abs, 'cov': cov}


def get_similar_cate(class_embeddings, ce, k=20):
    """Find k most similar categories"""
    keys = list(class_embeddings.keys())
    distances = {}
    for key in keys:
        distances[key] = torch.sum(F.pairwise_distance(ce, class_embeddings[key].cuda(), p=2))
    cates = sorted(distances.items(), key=lambda x: x[1])[:k]
    cates = [i[0] for i in cates]
    return cates


def get_ce(latents, cr_directions):
    """Get class embedding from latents using CR directions"""
    ce = []
    for i in range(latents.shape[0]):
        cr_code = torch.zeros_like(latents[0])
        for j in range(cr_directions.shape[1]):
            cr_code = cr_code + torch.dot(latents[i], cr_directions[i][j]) * cr_directions[i][j]
        ce.append(cr_code)
    ce = torch.stack(ce)
    return ce


def get_local_distribution(latents, cr_directions, ns, class_embeddings, k=20):
    """Get local distribution from similar categories"""
    ce = get_ce(latents, cr_directions)
    cates = get_similar_cate(class_embeddings, ce, k)
    local_ns = []
    for cate in cates:
        if cate in ns.keys():
            local_ns += ns[cate]
    return calc_statis(local_ns)


def get_crdirections(class_embeddings, r=30):
    """Get CR directions from class embeddings"""
    class_embeddings = torch.stack(list(class_embeddings.values()))
    class_embeddings = class_embeddings.permute(1, 0, 2).cuda()
    cr_directions = []
    for i in range(class_embeddings.shape[0]):
        cr_directions.append(torchOrth(class_embeddings[i], r))
    cr_directions = torch.stack(cr_directions)
    return cr_directions


def sampler(A, latents, dist, cr_dictionary, flag=True, alpha=1, l=50):
    """Sample new codes using local distribution"""
    ce = get_ce(latents[0], cr_dictionary).unsqueeze(0)
    means = dist['mean']
    covs = dist['cov']
    means_abs = torch.from_numpy(dist['mean_abs'])
    dws = []
    
    for i in range(means.shape[0]):
        n = torch.from_numpy(np.random.multivariate_normal(mean=means[i], cov=covs[i], size=1)).float().cuda()
        
        # Mask directions in A
        one = torch.ones_like(torch.from_numpy(means[0]))
        zero = torch.zeros_like(torch.from_numpy(means[0]))
        sorted_vals, inds = torch.sort(means_abs[i], descending=True)
        beta = sorted_vals[l]
        mask = torch.where(means_abs[i] > beta, one, zero).cuda()
        n = n * mask
        
        dw = torch.matmul(A[i], n.transpose(0, 1)).squeeze(-1)
        dws.append(dw)
    
    dws = torch.stack(dws)
    
    if flag:
        codes = torch.cat(((alpha * dws.unsqueeze(0) + ce[:, :6]), ce[:, 6:]), dim=1)
    else:
        codes = torch.cat(((alpha * dws.unsqueeze(0) + latents[:, :6]), latents[:, 6:]), dim=1)
    
    return codes


def generate_images(net, transform, class_embeddings, ns, cr_directions, cr_dictionary, 
                    test_data_path, output_path, opts):
    """Generate images using AGEWithFSE"""
    from_ims = os.listdir(test_data_path)
    
    # If testing multiple alphas
    if opts.test_alphas:
        alphas = np.linspace(opts.alpha_range[0], opts.alpha_range[1], opts.alpha_steps)
        print(f"[INFO] Testing {len(alphas)} alpha values: {alphas}")
    else:
        alphas = [opts.alpha]
    
    for alpha_val in alphas:
        alpha_dir = os.path.join(output_path, f'alpha_{alpha_val:.2f}')
        os.makedirs(alpha_dir, exist_ok=True)
        
        for from_im_name in tqdm(from_ims, desc=f'Alpha={alpha_val:.2f}'):
            from_im = Image.open(os.path.join(test_data_path, from_im_name))
            from_im = from_im.convert('RGB')
            from_im_tensor = transform(from_im)
            
            # Get original latents using FSE
            with torch.no_grad():
                # Dummy av_codes (we'll use SAGE sampling instead)
                dummy_av = torch.zeros(1, 18, 512).cuda()
                
                # Get codes using FSE encoder
                outputs = net.get_code(
                    from_im_tensor.unsqueeze(0).to("cuda").float(), 
                    dummy_av
                )
                latents = outputs['codes'].unsqueeze(0)  # [1, 18, 512]
            
            # Generate multiple samples
            for j in range(opts.n_images):
                cr_dic = cr_dictionary[:, :opts.t]
                
                # Get local distribution
                n_dist = get_local_distribution(
                    latents[0], cr_directions, ns, class_embeddings, opts.n_similar_cates
                )
                
                # Sample new codes (SAGE-style)
                sampled_codes = sampler(
                    net.ax.A, latents, n_dist, cr_dic, alpha=alpha_val
                )
                
                # Decode with FSE - using our amplification parameters
                with torch.no_grad():
                    # Use dummy av_codes and pass sampled codes directly
                    result = net.forward(
                        sampled_codes,
                        dummy_av,
                        input_code=True,
                        resize=True,
                        alpha=opts.ax_alpha,
                        feature_scale=opts.feature_scale
                    )
                    
                    res0 = tensor2im(result['y_hat'][0])
                
                # Save
                base_name = os.path.splitext(from_im_name)[0]
                im_save_path = os.path.join(alpha_dir, f'{base_name}_gen{j:03d}.jpg')
                Image.fromarray(np.array(res0)).save(im_save_path)
            
            # Also save reconstruction for comparison
            with torch.no_grad():
                recon = net.forward(
                    from_im_tensor.unsqueeze(0).to("cuda").float(),
                    dummy_av,
                    resize=True,
                    alpha=0.0,  # No Ax edits
                    feature_scale=opts.feature_scale
                )
                recon_img = tensor2im(recon['y_hat'][0])
            
            base_name = os.path.splitext(from_im_name)[0]
            recon_save_path = os.path.join(alpha_dir, f'{base_name}_recon.jpg')
            Image.fromarray(np.array(recon_img)).save(recon_save_path)
    
    print(f"[INFO] Generated images saved to {output_path}")


def main():
    args = parse_args()
    
    # Set seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    # Load model
    print(f"[INFO] Loading checkpoint from {args.checkpoint_path}")
    ckpt = torch.load(args.checkpoint_path, map_location='cpu')
    opts = ckpt['opts']
    opts.update(vars(args))
    
    # Ensure required keys
    if 'learn_in_w' not in opts:
        opts['learn_in_w'] = False
    if 'output_size' not in opts:
        opts['output_size'] = 1024
    
    opts = Namespace(**opts)
    
    # Initialize model
    net = AGEWithFSE(opts)
    net.eval()
    net.cuda()
    
    print(f"[INFO] Model loaded successfully")
    print(f"[INFO] Using amplification: amplifier={opts.use_edit_amplifier}, adaptive={opts.use_adaptive_scaler}")
    
    # Load transforms
    dataset_args = data_configs.DATASETS[opts.dataset_type]
    transforms_dict = dataset_args['transforms'](opts).get_transforms()
    transform = transforms_dict['transform_inference']
    
    # Load class embeddings
    print(f"[INFO] Loading class embeddings from {args.class_embedding_path}")
    class_embeddings = torch.load(args.class_embedding_path, map_location=torch.device("cpu"))
    
    # Compute CR directions
    print("[INFO] Computing CR directions...")
    cr_directions = get_crdirections(class_embeddings, r=10)
    cr_dictionary = get_crdirections(class_embeddings, r=-1)
    
    # Compute or load n distribution
    if args.compute_ns:
        if args.train_data_path is None:
            raise ValueError("--train_data_path required when --compute_ns is set")
        get_ns(net, transform, class_embeddings, args.train_data_path, args.n_distribution_path)
    
    ns_path = os.path.join(args.n_distribution_path, 'ns.pt')
    print(f"[INFO] Loading n distribution from {ns_path}")
    ns = torch.load(ns_path, map_location='cpu')
    
    # Generate images
    print("[INFO] Starting generation...")
    generate_images(
        net, transform, class_embeddings, ns, cr_directions, cr_dictionary,
        args.test_data_path, args.output_path, args
    )
    
    print("[INFO] Done!")


if __name__ == '__main__':
    main()