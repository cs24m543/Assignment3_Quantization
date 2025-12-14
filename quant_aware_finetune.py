"""
QAT finetune for pruned MobileNetV2 — auto-adapts model architecture to checkpoint
Patched to add robust fallbacks when converting/evaluating quantized modules on Windows / limited PyTorch builds.

Usage (same as before):
python quant_aware_finetune_adapt.py --pruned-checkpoint .\prune_runs_structured\final_pruned.pth --data .\data --batch-size 64 --qat-epochs 8 --lr 0.0005 --num-workers 0 --save-dir .\prune_runs_structured_qat

This patched version:
 - Gracefully handles cases where the quantized CPU conv kernel/op isn't available in the local PyTorch build.
 - Adds clearer error messages and fallbacks (save float QAT model / quantized state_dict) instead of crashing.
 - Ensures model is in train() before prepare_qat (prepare_qat requires training mode).
 - Ensures device consistency (model and inputs on same device) during evaluation.
 - Lowers memory pressure by moving model to CPU before final convert and evaluation (convert runs on CPU in many workflows).
"""

import os
import argparse
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import get_mobilenet_v2  # adjust if different in your repo

# ---------------- helpers ----------------
def get_parent_module_and_name(root_module, module_name):
    parts = module_name.split('.')
    parent = root_module
    for p in parts[:-1]:
        if not hasattr(parent, p):
            return None, None
        parent = getattr(parent, p)
    return parent, parts[-1]


def replace_module(root, module_name, new_module):
    parent, child_name = get_parent_module_and_name(root, module_name)
    if parent is None:
        raise KeyError(f"Parent not found for module {module_name}")
    setattr(parent, child_name, new_module)


def adapt_model_to_checkpoint(model, ckpt_state_dict, verbose=True):
    model_sd = model.state_dict()
    conv_weight_keys = [k for k, v in ckpt_state_dict.items() if k.endswith('.weight') and v.ndim == 4]
    bn_param_keys = [k for k, v in ckpt_state_dict.items() if (k.endswith('.weight') or k.endswith('.bias') or k.endswith('.running_mean') or k.endswith('.running_var')) and v.ndim == 1]

    replaced = []
    for conv_k in conv_weight_keys:
        mod_name = conv_k[:-len('.weight')]
        ck_w = ckpt_state_dict[conv_k]
        ck_out, ck_in, kh, kw = ck_w.shape

        if conv_k in model_sd:
            model_shape = model_sd[conv_k].shape
            if tuple(model_shape) == tuple(ck_w.shape):
                continue
        parent, child = get_parent_module_and_name(model, mod_name)
        if parent is None:
            if verbose:
                print(f"WARNING: module {mod_name} not found in model — skipping")
            continue
        orig_mod = getattr(parent, child)
        if isinstance(orig_mod, nn.Conv2d):
            new_conv = nn.Conv2d(
                in_channels=ck_in,
                out_channels=ck_out,
                kernel_size=orig_mod.kernel_size,
                stride=orig_mod.stride,
                padding=orig_mod.padding,
                dilation=orig_mod.dilation,
                groups=orig_mod.groups if orig_mod.groups in (1, ck_in, ck_out) else 1,
                bias=(orig_mod.bias is not None)
            )
            replace_module(model, mod_name, new_conv)
            replaced.append(('conv', mod_name, (ck_out, ck_in, kh, kw)))
            if verbose:
                print(f"Replaced Conv2d {mod_name} -> out:{ck_out} in:{ck_in} kernel:{kh}x{kw}")
        else:
            if verbose:
                print(f"Module {mod_name} is not Conv2d (is {type(orig_mod)}). Skipping conv replace.")

    bn_modules = set()
    for k in bn_param_keys:
        bn_modules.add(k.rsplit('.', 1)[0])
    for bn_mod in bn_modules:
        possible_keys = [bn_mod + suffix for suffix in ('.weight', '.running_mean', '.bias', '.running_var')]
        found = None
        for pk in possible_keys:
            if pk in ckpt_state_dict:
                found = pk
                break
        if found is None:
            continue
        target_shape = ckpt_state_dict[found].shape
        target_features = int(target_shape[0])

        if bn_mod in model_sd:
            if model_sd[bn_mod].shape == target_shape:
                continue

        parent, child = get_parent_module_and_name(model, bn_mod)
        if parent is None:
            if verbose:
                print(f"WARNING: BN module {bn_mod} not found in model — skipping")
            continue
        orig_mod = getattr(parent, child)
        if isinstance(orig_mod, nn.BatchNorm2d):
            new_bn = nn.BatchNorm2d(num_features=target_features,
                                    eps=orig_mod.eps, momentum=orig_mod.momentum,
                                    affine=orig_mod.affine, track_running_stats=orig_mod.track_running_stats)
            replace_module(model, bn_mod, new_bn)
            replaced.append(('bn', bn_mod, target_features))
            if verbose:
                print(f"Replaced BatchNorm2d {bn_mod} -> num_features:{target_features}")
        else:
            if verbose:
                print(f"Module {bn_mod} is not BatchNorm2d (is {type(orig_mod)}). Skipping BN replace.")

    return replaced


# ---------------- data builders ----------------
def build_dataloaders(data_dir, batch_size, num_workers):
    mean = (0.485, 0.456, 0.406); std = (0.229, 0.224, 0.225)
    train_t = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_t = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    trainset = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_t)
    testset  = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=test_t)
    pin = True if torch.cuda.is_available() else False
    train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin)
    test_loader  = DataLoader(testset,  batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin)
    return train_loader, test_loader


@torch.no_grad()
def evaluate(model, loader, device):
    # ensure model and inputs are on same device
    model.to(device)
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        preds = out.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total


def load_and_adapt_model(pruned_ckpt_path, device, verbose=True):
    ck = torch.load(pruned_ckpt_path, map_location='cpu')
    sd = ck.get('model_state_dict', ck)
    sd = {k.replace('module.', ''): v for k, v in sd.items()}

    model = get_mobilenet_v2(num_classes=10, pretrained=True)
    if verbose:
        print("Created base MobileNetV2 (unpruned). Now adapting architecture to checkpoint shapes...")

    replaced = adapt_model_to_checkpoint(model, sd, verbose=verbose)
    if verbose:
        print("Replacements done:", len(replaced))
    load_res = model.load_state_dict(sd, strict=False)
    if verbose:
        print("Final load_state_dict(strict=False) result:", load_res)
    return model


# ---------------- fuse helper ----------------
def fuse_mobilenetv2(model):
    from torch.quantization import fuse_modules
    try:
        if hasattr(model.features[0], 'conv'):
            fuse_modules(model.features[0].conv, ['0', '1', '2'], inplace=True)
    except Exception:
        pass
    for idx, block in enumerate(model.features):
        if hasattr(block, 'conv') and isinstance(block.conv, nn.Sequential):
            seq = block.conv
            i = 0
            while i < len(seq) - 1:
                a = seq[i]; b = seq[i+1]
                if isinstance(a, nn.Conv2d) and isinstance(b, nn.BatchNorm2d):
                    if i+2 < len(seq) and isinstance(seq[i+2], (nn.ReLU, nn.ReLU6)):
                        try:
                            fuse_modules(seq, [str(i), str(i+1), str(i+2)], inplace=True)
                            i += 3
                            continue
                        except Exception:
                            pass
                    try:
                        fuse_modules(seq, [str(i), str(i+1)], inplace=True)
                    except Exception:
                        pass
                i += 1
    return model


# ---------------- main QAT flow ----------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pruned-checkpoint', default=r'.\prune_runs_structured\final_pruned.pth')
    parser.add_argument('--data', default=r'./data')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--qat-epochs', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--save-dir', default=r'.\prune_runs_structured_qat')
    parser.add_argument('--backend', default=None, choices=[None, 'fbgemm', 'qnnpack'])
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Device:", device)

    train_loader, test_loader = build_dataloaders(args.data, args.batch_size, args.num_workers)

    model = load_and_adapt_model(args.pruned_checkpoint, device, verbose=True)
    model.to(device)

    print("Evaluating FP32 pruned model (after adaptation)...")
    acc_before = evaluate(model, test_loader, device)
    print(f"FP32 pruned model test acc: {acc_before:.2f}%")

    print("Fusing model modules (best-effort) ...")
    model.eval()
    model = fuse_mobilenetv2(model)

    if args.backend is None:
        backend = 'fbgemm' if ('fbgemm' in torch.backends.quantized.supported_engines) else 'qnnpack'
    else:
        backend = args.backend
    print("Quant backend:", backend)
    try:
        torch.backends.quantized.engine = backend
    except Exception:
        print("Warning: could not set quantized backend; continuing with default engine.")

    qconfig = torch.quantization.get_default_qat_qconfig(backend)
    model.qconfig = qconfig

    # ensure training mode as prepare_qat requires this
    print("Switching model to train() then preparing QAT (inserting observers)...")
    model.train()
    try:
        torch.quantization.prepare_qat(model, inplace=True)
    except AssertionError as e:
        # unlikely but keep clear message
        raise RuntimeError("prepare_qat requires model.training==True — make sure to call model.train() before this step") from e

    # move model to device (GPU if available) for QAT training - beware memory
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)

    best_acc = -1.0
    for epoch in range(1, args.qat_epochs + 1):
        model.train()
        epoch_loss = 0.0
        total = 0
        correct = 0
        t0 = time.time()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * xb.size(0)
            preds = out.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)
        train_acc = 100.0 * correct / total
        val_acc = evaluate(model, test_loader, device)
        print(f"Epoch {epoch}/{args.qat_epochs} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% | Time {time.time()-t0:.1f}s")
        if val_acc > best_acc:
            best_acc = val_acc
            save_fp = os.path.join(args.save_dir, f"best_qat_float_ep{epoch}_{val_acc:.2f}.pth")
            torch.save({'model_state_dict': model.state_dict()}, save_fp)
            print("Saved:", save_fp)

    # convert to int8 on CPU — many workflows convert on CPU to use CPU kernels
    print("Converting QAT model to int8 (CPU) ...")
    model.to('cpu')
    model.eval()

    quantized = None
    convert_failed = False
    try:
        quantized = torch.quantization.convert(model, inplace=False)
    except Exception as e:
        print("convert() failed (this may be due to your PyTorch build not exposing quantized CPU kernels). Error:", e)
        print("Falling back to saving float QAT model and quantized state_dict (if possible).")
        convert_failed = True

    # Save results appropriately
    if quantized is not None:
        try:
            torch.save(quantized, os.path.join(args.save_dir, "final_pruned_int8_full.pt"))
            print("Saved full quantized module:", os.path.join(args.save_dir, "final_pruned_int8_full.pt"))
        except Exception:
            torch.save({'model_state_dict': quantized.state_dict()}, os.path.join(args.save_dir, "final_pruned_int8.pth"))
            print("Saved quantized state_dict:", os.path.join(args.save_dir, "final_pruned_int8.pth"))

        # Evaluate quantized model on CPU; wrap in try/except to provide helpful message when op missing
        try:
            cpu_test_loader = DataLoader(datasets.CIFAR10(root=args.data, train=False, download=True, transform=transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))
            ])), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=False)

            quantized.to('cpu')
            acc_int8 = evaluate(quantized, cpu_test_loader, torch.device('cpu'))
            print(f"INT8 model test acc (CPU): {acc_int8:.2f}%")
        except NotImplementedError as nie:
            print("Could not evaluate full quantized module on this machine/PyTorch build (missing quantized ops).")
            print("Error from backend:", nie)
            print("Saved the quantized module but cannot run it here. To run int8 model you need a PyTorch build with QuantizedCPU kernels (or run on a system with QuantizedCUDA enabled).")
        except Exception as e:
            print("Unexpected error while evaluating int8 model:", e)
    else:
        # conversion failed — save QAT float model + try to save quantized-like state_dict for inspection
        float_save = os.path.join(args.save_dir, "final_pruned_qat_float_fallback.pth")
        torch.save({'model_state_dict': model.state_dict()}, float_save)
        print("Saved final QAT FP32 (with observers) to:", float_save)
        if hasattr(model, 'state_dict'):
            try:
                # attempting to emulate saving quantized state_dict (this won't be a real int8 model)
                torch.save({'model_state_dict': model.state_dict()}, os.path.join(args.save_dir, "final_pruned_qat_float_state_dict.pth"))
                print("Saved QAT float state_dict for reference.")
            except Exception:
                pass
        print("Note: conversion to an actual int8 module failed. If you want to run an int8 model locally, consider using a PyTorch wheel with quantized CPU kernels or run conversion on a Linux machine where fbgemm is supported.")

    # always save final FP QAT float state (with observers) so user can reload and resume
    try:
        torch.save({'model_state_dict': model.state_dict()}, os.path.join(args.save_dir, "final_pruned_qat_float.pth"))
        print("Saved final QAT FP32 (with observers).")
    except Exception as e:
        print("Warning: failed to save final QAT FP32 state:", e)

if __name__ == "__main__":
    main()
