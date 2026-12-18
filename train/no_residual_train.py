import os
import math
import yaml
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch.distributed as dist
import torch.nn.functional as F
from contextlib import nullcontext
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from src.model_no_residual_connection.no_residual_model import LLadaModel          
from data.dataset import TinyStoriesDataset
from utils.seed import set_seed, seed_worker, get_torch_generator
from utils.checkpoints import CheckpointManager
from utils.logging import setup_logger
from utils.wandb_logging import WandbLogger
from utils.profiling import PyTorchProfiler


def get_lr(step,total,cfg):

    if step < cfg["warmup_steps"]:

        return cfg["lr"] * (step + 1) / cfg["warmup_steps"]

    p = (step - cfg["warmup_steps"]) / max(1, total - cfg["warmup_steps"])

    return cfg["min_lr"] + 0.5 * (cfg["lr"] - cfg["min_lr"]) * (1 + math.cos(math.pi * p))


def add_noise(x,mask_id,max_time_steps,gen=None):
   
    B, L = x.shape
    t = torch.rand(B,device=x.device,generator=gen)
    p = (1 - 1e-3) * t + 1e-3                                      
    masked = torch.rand(B,L,device=x.device,generator=gen) < p[:, None]
    noisy = torch.where(masked, mask_id, x)
    t_idx = (p * (max_time_steps - 1)).round().long()               

    return noisy,masked,p,t_idx


def diffusion_loss(model,x,mask_id,max_time_steps,gen=None):
   
    noisy,masked,p,t_idx = add_noise(x,mask_id,max_time_steps,gen)

    with torch.autocast("cuda",dtype=torch.float16):

        logits = model(noisy, t_idx)

    ce = F.cross_entropy(logits.float().view(-1, logits.size(-1)), x.view(-1), reduction="none").view_as(x)

    return (ce * masked / p[:, None]).sum() / x.numel()


@torch.no_grad()
def evaluate(model,loader,iters,device,mask_id,max_time_steps):

    model.eval()
    gen = torch.Generator(device=device).manual_seed(0)             
    losses = []

    for i,x in enumerate(loader):

        if i >= iters:

            break

        losses.append(diffusion_loss(model,x.to(device),mask_id,max_time_steps,gen))

    model.train()
    loss = torch.stack(losses).mean()

    if dist.is_initialized():

        dist.all_reduce(loss,op=dist.ReduceOp.AVG)

    return loss.item()


def main():

    cfg = yaml.safe_load(open("configs/config.yaml",encoding="utf-8"))
    m, t, ns = cfg["model"],cfg["train"],cfg["nsight"]
    mask_id, T = cfg["tokenizer"]["mask_id"],m["max_time_steps"]
    is_ddp = t["is_ddp"]

    if is_ddp:

        dist.init_process_group("nccl")
        rank, world = dist.get_rank(),dist.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])

    else:

        rank,world,local_rank = 0,1,0

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda",local_rank)
    is_main = rank == 0

    set_seed(t["seed"] + rank,deterministic=False)

    log = setup_logger("train") if is_main else None

    wb = WandbLogger(cfg["wandb"]["project"],run_name=cfg["wandb"]["run_name"],config=cfg,
                     mode=cfg["wandb"]["mode"],
                     enabled=cfg["wandb"]["enabled"] and is_main)

    ckpt = CheckpointManager(t["checkpoint_dir"]) if is_main else None

    train_ds = TinyStoriesDataset(cfg["data"]["train_path"], m["max_seq_len"])
    val_ds = TinyStoriesDataset(cfg["data"]["validation_path"], m["max_seq_len"])
    train_sampler = DistributedSampler(train_ds, world, rank, shuffle=True, seed=t["seed"]) if is_ddp else None
    val_sampler = DistributedSampler(val_ds, world, rank, shuffle=False) if is_ddp else None

    kw = dict(batch_size=t["batch_size"], num_workers=2, pin_memory=True,
              drop_last=True, worker_init_fn=seed_worker)
    train_loader = DataLoader(train_ds, sampler=train_sampler, shuffle=train_sampler is None,
                              generator=get_torch_generator(t["seed"] + rank), **kw)
    val_loader = DataLoader(val_ds, sampler=val_sampler, **kw)

    raw_model = LLadaModel(cfg["tokenizer"]["vocab_size"], T, m["multiple_of"], m["d_model"],
                           m["n_heads"], m["max_seq_len"], True, m["n_layers"], m["dropout"],
                           m["n_kv_heads"], m["rope_base"],m["weight_tying"]).to(device)
    model = DDP(raw_model, device_ids=[local_rank]) if is_ddp else raw_model

    if is_main:

        n_params = sum(p.numel() for p in raw_model.parameters())
        log.info(f"params: {n_params/1e6:.1f}M | world size: {world} | ddp: {is_ddp}")
        wb.watch(raw_model)

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]

    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": t["weight_decay"]},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=t["lr"], betas=(0.9, 0.95), fused=True)

    scaler = torch.amp.GradScaler("cuda")

    accum = t["grad_accum_steps"]
    steps_per_epoch = len(train_loader) // accum
    total_steps = steps_per_epoch * t["epochs"]
    max_steps = t.get("max_steps")

    prof = None

    if cfg["profiler"]["enabled"] and is_main:

        p = cfg["profiler"]
        prof = PyTorchProfiler(p["log_dir"], p["wait"], p["warmup"], p["active"],
                               p["repeat"], export_mode="tensorboard")
        prof.start()

    history = {"step": [], "train_loss": [], "val_step": [], "val_loss": []}
    step, running, done = 0, 0.0, False
    model.train()

    for epoch in range(t["epochs"]):

        if is_ddp:

            train_sampler.set_epoch(epoch)

        for micro,x in enumerate(train_loader):               

            x = x.to(device, non_blocking=True)
            last_micro = (micro + 1) % accum == 0

            ctx = model.no_sync() if (is_ddp and not last_micro) else nullcontext()

            with ctx:

                with torch.cuda.nvtx.range("forward"):

                    loss = diffusion_loss(model, x, mask_id, T)

                with torch.cuda.nvtx.range("backward"):

                    scaler.scale(loss / accum).backward()

            running += loss.item() / accum

            if not last_micro:

                continue

            lr = get_lr(step, total_steps, t)

            for g in opt.param_groups:

                g["lr"] = lr

            with torch.cuda.nvtx.range("optimizer"):

                scaler.unscale_(opt)
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

            step += 1

            if ns["enabled"]:

                if step == ns["start_step"]:

                    torch.cuda.cudart().cudaProfilerStart()

                if step == ns["end_step"]:

                    torch.cuda.cudart().cudaProfilerStop()

            if prof:

                prof.step()

            if step % t["log_interval"] == 0:

                avg = torch.tensor(running / t["log_interval"], device=device)

                if is_ddp:

                    dist.all_reduce(avg, op=dist.ReduceOp.AVG)

                if is_main:

                    log.info(f"step {step}/{total_steps} | loss {avg.item():.4f} | "
                             f"lr {lr:.2e} | gnorm {gnorm:.2f}")
                    wb.log({"train/loss": avg.item(), "train/lr": lr}, step=step)
                    history["step"].append(step)
                    history["train_loss"].append(avg.item())

                running = 0.0

            if step % t["eval_interval"] == 0:

                val = evaluate(model, val_loader, t["eval_iters"], device, mask_id, T)

                if is_main:

                    log.info(f"step {step} | val loss {val:.4f}")
                    wb.log({"val/loss": val}, step=step)
                    history["val_step"].append(step)
                    history["val_loss"].append(val)

                    if step % t["save_interval"] == 0:

                        ckpt.save(raw_model, opt, None, epoch, step, metric=val)

            if max_steps and step >= max_steps:

                done = True
                break

        if done:

            break

    if prof:

        prof.stop()
        prof.summary(row_limit=15)

    if is_main:

        ckpt.save(raw_model, opt, None, t["epochs"], step)
        plt.figure(figsize=(8, 5))
        plt.plot(history["step"], history["train_loss"], label="train")
        plt.plot(history["val_step"], history["val_loss"], "o-", label="val")
        plt.xlabel("step"); plt.ylabel("loss"); plt.yscale("log"); plt.legend(); plt.grid(alpha=.3)
        os.makedirs(os.path.dirname(t["plot_path"]), exist_ok=True)
        plt.savefig(t["plot_path"], dpi=150, bbox_inches="tight")
        log.info(f"saved plot to {t['plot_path']}")
        wb.finish()

    if is_ddp:

        dist.destroy_process_group()


if __name__ == "__main__":

    main()