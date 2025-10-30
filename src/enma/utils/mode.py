import os
import torch
import socket

CUDA = True

def to_cuda(*args, use_cpu=False):
    """
    Move tensors to CUDA.
    """
    if not CUDA or use_cpu:
        if len(args) == 1:
            return args[0]
        else:
            return args
    if len(args) == 1:
        return None if args[0] is None else args[0].cuda()
    else:
        return [None if x is None else x.cuda() for x in args]

def init_distributed_mode(cfg):
    """
    Handle single and multi-GPU / multi-node.
    Initialize the following variables:
        - n_nodes
        - node_id
        - local_rank
        - global_rank
        - world_size
    """

    cfg.cuda.world_size = int(os.environ.get("WORLD_SIZE", 1))

    # multi-GPU job (local or multi-node) - jobs started with torch.distributed.launch
    if cfg.cuda.world_size > 1:

        # read environment variables
        cfg.cuda.global_rank = int(os.environ["RANK"])
        cfg.cuda.local_rank = int(os.environ["LOCAL_RANK"])
        cfg.cuda.n_gpu_per_node = int(os.environ.get("NGPU", cfg.cuda.world_size))

        # number of nodes / node ID
        cfg.cuda.n_nodes = cfg.cuda.world_size // cfg.cuda.n_gpu_per_node
        cfg.cuda.node_id = cfg.cuda.global_rank // cfg.cuda.n_gpu_per_node

    # local job (single GPU)
    else:
        cfg.cuda.local_rank = 0
        cfg.cuda.n_nodes = 1
        cfg.cuda.node_id = 0
        cfg.cuda.local_rank = 0
        cfg.cuda.global_rank = 0
        cfg.cuda.world_size = 1
        cfg.cuda.n_gpu_per_node = 1

    # sanity checks
    assert cfg.cuda.n_nodes >= 1
    assert 0 <= cfg.cuda.node_id < cfg.cuda.n_nodes
    assert 0 <= cfg.cuda.local_rank <= cfg.cuda.global_rank < cfg.cuda.world_size
    assert cfg.cuda.world_size == cfg.cuda.n_nodes * cfg.cuda.n_gpu_per_node

    # define whether this is the master process / if we are in distributed mode
    cfg.cuda.is_master = cfg.cuda.node_id == 0 and cfg.cuda.local_rank == 0
    cfg.cuda.multi_node = cfg.cuda.n_nodes > 1
    cfg.cuda.multi_gpu = cfg.cuda.world_size > 1

    if cfg.cuda.multi_gpu:
        # summary
        PREFIX = "%i - " % cfg.cuda.global_rank
        if cfg.cuda.local_rank == 0:
            print(PREFIX + "Number of nodes: %i" % cfg.cuda.n_nodes)
            print(PREFIX + "Node ID        : %i" % cfg.cuda.node_id)
            print(PREFIX + "Local rank     : %i" % cfg.cuda.local_rank)
            print(PREFIX + "Global rank    : %i" % cfg.cuda.global_rank)
            print(PREFIX + "World size     : %i" % cfg.cuda.world_size)
            print(PREFIX + "GPUs per node  : %i" % cfg.cuda.n_gpu_per_node)
            print(PREFIX + "Master         : %s" % str(cfg.cuda.is_master))
            print(PREFIX + "Multi-node     : %s" % str(cfg.cuda.multi_node))
            print(PREFIX + "Multi-GPU      : %s" % str(cfg.cuda.multi_gpu))
            print(PREFIX + "Hostname       : %s" % socket.gethostname())

    # set GPU device
    if not cfg.cuda.cpu:
        torch.cuda.set_device(cfg.cuda.local_rank)

    # initialize multi-GPU
    if cfg.cuda.multi_gpu:

        # http://pytorch.apachecn.org/en/0.3.0/distributed.html#environment-variable-initialization
        # 'env://' will read these environment variables:
        # MASTER_PORT - required; has to be a free port on machine with rank 0
        # MASTER_ADDR - required (except for rank 0); address of rank 0 node
        # WORLD_SIZE - required; can be set either here, or in a call to init function
        # RANK - required; can be set either here, or in a call to init function
        if cfg.cuda.local_rank == 0:
            print("Initializing PyTorch distributed ...")
        torch.distributed.init_process_group(
            init_method="env://",
            backend="nccl",
        )