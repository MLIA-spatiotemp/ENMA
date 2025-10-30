import os
import wandb

def get_run_dir(cfg):
    return (
        os.path.join(os.getenv("WANDB_DIR"),
                     f"wandb/{cfg.wandb.dir}/{cfg.data.dataset_name}") 
        if cfg.wandb.dir is not None else None
        )

def init_wandb(cfg, tags):
    if 'jz' in tags:
        cfg.wandb.name = f'jz-{str(os.environ["SLURM_JOBID"])}-{cfg.data.dataset_name}-{cfg.model.name}'
    if cfg.wandb.activate:
        run = wandb.init(
            entity=cfg.wandb.entity,
            project=cfg.wandb.project,
            name=cfg.wandb.name,
            id=cfg.wandb.id,
            dir=cfg.wandb.dir,
            resume='allow',
        )
        run.tags = tags
        return run, wandb.run.name
    else:
        run = wandb.init(
            entity=cfg.wandb.entity,
            project=cfg.wandb.project,
            name=cfg.wandb.name,
            id=cfg.wandb.id,
            dir=cfg.wandb.dir,
            resume='allow',
            mode='disabled'
        )
        run.tags = tags
        return run, wandb.run.name