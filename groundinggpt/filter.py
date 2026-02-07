import numpy as np

def hampel_filter_1d(data, window_size=5, n_sigma=1):
    new_data = data.copy()
    k = window_size // 2
    n = len(data)
    for i in range(n):
        left = max(0, i - k)
        right = min(n, i + k + 1)
        window = data[left:right]
        median = np.median(window)
        mad = np.median(np.abs(window - median))
        if mad == 0:
            continue
        if abs(data[i] - median) > n_sigma * mad:
            new_data[i] = median
    return new_data

def hampel_filter(points, window_size=5, n_sigma=3):
    xs = np.array([p[0] for p in points])
    ys = np.array([p[1] for p in points])
    filtered_x = hampel_filter_1d(xs, window_size, n_sigma)
    filtered_y = hampel_filter_1d(ys, window_size, n_sigma)
    return list(zip(filtered_x, filtered_y))

# 使用示例
# filtered_points = hampel_filter(points)