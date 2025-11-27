"""
Go game analysis functions for SGF files and correlation analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple, Union
from sgfmill import ascii_boards, sgf, sgf_moves


def valid_counts_array(board_size: int) -> np.ndarray:
    """
    Create a valid counts array for correlation normalization.
    
    Args:
        board_size: Size of the Go board (typically 19)
        
    Returns:
        2D numpy array of valid counts for each displacement
    """
    valid_counts = np.ones((2 * board_size, 2 * board_size))
    for dx in range(-board_size + 1, board_size):
        for dy in range(-board_size + 1, board_size):
            valid_counts[dx % (2 * board_size), dy % (2 * board_size)] = (
                (board_size - abs(dx)) * (board_size - abs(dy))
            )
    return valid_counts


def two_point_correlation(
    grid: np.ndarray, 
    valid_counts: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Compute the two-point correlation function for a Go board grid.
    
    Args:
        grid: 2D numpy array representing the board state
              (1 for black, -1 for white, 0 for empty)
        valid_counts: Pre-computed valid counts array for normalization
        
    Returns:
        2D correlation matrix with zero displacement at the center
    """
    if valid_counts is None:
        board_size = grid.shape[0]
        valid_counts = valid_counts_array(board_size)
    
    # Zero-pad the grid to avoid boundary effects
    n_rows, n_cols = grid.shape
    padded_grid = np.zeros((2 * n_rows, 2 * n_cols))
    padded_grid[:n_rows, :n_cols] = grid
    
    # Compute FFT and power spectrum
    fft_grid = np.fft.fft2(padded_grid)
    power_spectrum = fft_grid * np.conj(fft_grid)
    
    # Inverse FFT to get raw correlation
    correlation = np.fft.ifft2(power_spectrum).real
    
    # Normalize by valid counts and set zero displacement to 1
    correlation /= valid_counts
    correlation /= correlation[0, 0]
    
    # Center the grid with dx=0, dy=0 at the center and remove padding
    centered_grid = np.roll(
        correlation, 
        shift=(n_rows - 1, n_cols - 1), 
        axis=(0, 1)
    )[:-1, :-1]
    
    return centered_grid


def visualize_grid_with_custom_range(
    grid: np.ndarray, 
    vmin: float = -1, 
    vmax: float = 1, 
    title: str = "2D Grid Visualization",
    figsize: Tuple[int, int] = (6, 6),
    colormap: str = 'RdBu'
) -> None:
    """
    Visualize a 2D grid with a custom color range.
    
    Args:
        grid: 2D numpy array to visualize
        vmin: Minimum value for the colormap
        vmax: Maximum value for the colormap
        title: Title for the plot
        figsize: Figure size as (width, height)
        colormap: Matplotlib colormap name
    """
    plt.figure(figsize=figsize)
    plt.imshow(grid, cmap=colormap, interpolation='nearest', vmin=vmin, vmax=vmax)
    plt.colorbar(label=f"Value ({vmin} to {vmax})")
    plt.title(f"{title}")
    plt.xlabel("Columns")
    plt.ylabel("Rows")
    plt.show()


def sgf_to_grid(
    sgf_path: str, 
    print_grid: bool = False, 
    board_size: int = 19, 
    end_move: Optional[int] = None
) -> Optional[np.ndarray]:
    """
    Convert an SGF file to a numpy grid representation.
    
    Args:
        sgf_path: Path to the SGF file
        print_grid: Whether to print ASCII representation of the board
        board_size: Expected board size (games with different sizes are ignored)
        end_move: If specified, only play moves up to this number
        
    Returns:
        2D numpy array representing the board state, or None if invalid
        (1 for black stones, -1 for white stones, 0 for empty)
        
    Raises:
        Exception: If SGF file is malformed or contains illegal moves
    """
    try:
        with open(sgf_path, "rb") as f:
            sgf_src = f.read()
    except (IOError, OSError) as e:
        raise Exception(f"Could not read SGF file: {e}")
    
    try:
        sgf_game = sgf.Sgf_game.from_bytes(sgf_src)
    except ValueError:
        raise Exception("Invalid SGF file format")
    
    if sgf_game.get_size() != board_size:
        return None
    
    try:
        board, plays = sgf_moves.get_setup_and_moves(sgf_game)
    except ValueError as e:
        raise Exception(f"Error parsing SGF moves: {e}")
    
    if len(plays) < 100:
        return None
    
    if end_move is not None:
        plays = plays[:end_move]
    
    for colour, move in plays:
        if move is None:
            continue
        row, col = move
        try:
            board.play(row, col, colour)
        except ValueError:
            raise Exception("Illegal move in SGF file")
    
    if print_grid:
        print(ascii_boards.render_board(board))
        print()
    
    grid = np.zeros((board_size, board_size), dtype=int)
    
    for row in range(board_size):
        for col in range(board_size):
            stone = board.get(row, col)
            if stone == 'b':
                grid[row, col] = 1  # Black stone
            elif stone == 'w':
                grid[row, col] = -1  # White stone
            else:  # Empty position
                grid[row, col] = 0
    
    return grid


def analyze_correlation_from_files(
    file_pattern: str,
    board_size: int = 19,
    end_move: Optional[int] = None,
    visualization_range: Tuple[float, float] = (-0.05, 0.05)
) -> Tuple[np.ndarray, int]:
    """
    Analyze correlation patterns from multiple SGF files.
    
    Args:
        file_pattern: Glob pattern for SGF files
        board_size: Size of the Go board
        end_move: If specified, only analyze moves up to this number
        visualization_range: Range for correlation visualization
        
    Returns:
        Tuple of (average_correlation_matrix, number_of_games_analyzed)
    """
    import glob
    
    files = glob.glob(file_pattern)
    
    num_games = 0
    correlation_sum = np.zeros((2 * board_size - 1, 2 * board_size - 1))
    valid_counts = valid_counts_array(board_size)
    
    for file_path in files:
        try:
            grid = sgf_to_grid(file_path, board_size=board_size, end_move=end_move)
            if grid is not None:
                correlation_sum += two_point_correlation(grid, valid_counts)
                num_games += 1
        except Exception as e:
            print(f"Skipping file {file_path}: {e}")
            continue
    
    if num_games == 0:
        raise ValueError("No valid games found")
    
    average_correlations = correlation_sum / num_games
    
    # Visualize results
    visualize_grid_with_custom_range(
        average_correlations, 
        vmin=visualization_range[0], 
        vmax=visualization_range[1],
        title=f"Average Correlations ({num_games} games)"
    )
    
    print(f'Average of {num_games} games')
    
    return average_correlations, num_games


def plot_radial_correlation(
    correlations: np.ndarray,
    board_size: int = 19,
    direction: str = 'horizontal'
) -> None:
    """
    Plot correlation values along a specific direction from the center.
    
    Args:
        correlations: 2D correlation matrix
        board_size: Size of the Go board
        direction: 'horizontal', 'vertical', or 'diagonal'
    """
    center = board_size - 1
    
    if direction == 'horizontal':
        to_plot = correlations[center, center + 1:]
    elif direction == 'vertical':
        to_plot = correlations[center + 1:, center]
    elif direction == 'diagonal':
        # Extract diagonal elements
        max_offset = min(correlations.shape[0] - center - 1, correlations.shape[1] - center - 1)
        to_plot = [correlations[center + i, center + i] for i in range(1, max_offset)]
    else:
        raise ValueError("Direction must be 'horizontal', 'vertical', or 'diagonal'")
    
    plt.figure(figsize=(8, 6))
    # Start x-axis at distance 1
    x_values = range(1, len(to_plot) + 1)
    plt.plot(x_values, to_plot, color='blue', marker='o', alpha=0.7)
    plt.grid(True)
    plt.xlabel('Distance from center')
    plt.ylabel('Correlation')
    plt.title(f'{direction.capitalize()} Correlation Profile')
    plt.show()