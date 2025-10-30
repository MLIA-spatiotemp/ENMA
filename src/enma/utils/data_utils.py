import torch

def spt_batch_different_irregular_subsampling(u, grid, min_ratio_input=0.2, min_ratio_output=0.5):

    B, T, X, C = u.shape
    _, _, _, D = grid.shape
    device = u.device
    
    # grids 1
    # sample number of points to keep
    draw_ratio = torch.rand(1, device=device) * (1 - min_ratio_input) + min_ratio_input
    partial_grid_size = int(draw_ratio * X)

    # Create draw indexes: grids are different for each trajectory but keep the same number of points
    permutations = [
        torch.randperm(X)[:partial_grid_size].unsqueeze(0)  # remove 0 to keep it for BCs
        for ii in range(B)
    ]

    for ii in range(B):
        permutations[ii], _ = torch.sort(permutations[ii])

    permutations = torch.cat(permutations, axis=0).to(device) # B, X
    small_u_1 = torch.gather(u, 2, permutations.unsqueeze(1).unsqueeze(-1).repeat(1, T, 1, C))
    small_grid_1 = torch.gather(grid, 2, permutations.unsqueeze(1).unsqueeze(-1).repeat(1, T, 1, D))

    # grids 2
    # sample number of points to keep
    draw_ratio = torch.rand(1, device=device) * (1 - min_ratio_output) + min_ratio_output
    partial_grid_size = int(draw_ratio * X)

    # Create draw indexes: grids are different for each trajectory but keep the same number of points
    permutations = [
        torch.randperm(X)[:partial_grid_size].unsqueeze(0)  # remove 0 to keep it for BCs
        for ii in range(B)
    ]

    for ii in range(B):
        permutations[ii], _ = torch.sort(permutations[ii])

    permutations = torch.cat(permutations, axis=0).to(device) # B, X
    small_u_2 = torch.gather(u, 2, permutations.unsqueeze(1).unsqueeze(-1).repeat(1, T, 1, C))
    small_grid_2 = torch.gather(grid, 2, permutations.unsqueeze(1).unsqueeze(-1).repeat(1, T, 1, D))


    return small_u_1, small_grid_1, small_u_2, small_grid_2