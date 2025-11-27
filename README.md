# Go Game Correlation Analysis

This project analyzes spatial correlation patterns in professional Go games using two-point correlation functions.

## Results

### Full Game Analysis
![Full Game Correlations](corr.png)

Analysis of complete games shows the spatial correlation patterns across the entire board. The correlation matrix reveals how stone placement at one position influences placement at other positions, with the center representing zero displacement, and normalized to one. The range of plotted correlations is reduced to improve interpretability.

### Horizontal Correlation Profile
![Horizontal Correlation Profile](horiz.png)

The horizontal correlation profile shows how correlation strength varies with distance from a reference point. The rapid decay and oscillating pattern reveals the characteristic length scales of stone interaction in professional Go play. The system displays short-range antiferromagnetic-like behavior, indicating that stones tend to be placed in opposition at close distances. The feature between distances 10-14 is due to the typical opening *fuseki*.

### Early Game Analysis (First 100 Moves)
![Early Game Correlations](corr_100.png)

When analyzing only the first 100 moves of each game, we observe different correlation patterns that more strongly reflect the opening and early middle game strategies. Stones are typically not yet reinforced by like-colored stones, and diagonal enemy approaches are more prominent.

## Data

The analysis is based on [Smart Game Format (SGF) files](https://homepages.cwi.nl/~aeb/go/games/games/) from professional games by world champion Cho Chikun. Each game is converted to a numerical grid where black stones = +1, white stones = -1, and empty positions = 0.