// Training-only optical coefficients for selected rays of a tiled, sorted
// volumetric field. Include occlusion by every Gaussian, even when the
// requested basis contains only a subset. A row may be requested twice.
extern "C" __global__ void exposure(
    int rows, const int *xy, const int *shape, const int *offsets,
    const int *sorted, const float *uv, const float *conic,
    const float *opacity, const int *local,
    int *out_ids, float *out_alpha, int *counts) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    int px = xy[row * 2], py = xy[row * 2 + 1];
    int tiles = shape[0], width = shape[1], tile = shape[2];
    int size = shape[3], limit = shape[4], points = shape[5];
    int cell = (py / tile) * width + px / tile;
    if (px < 0 || py < 0 || px >= width * tile || cell < 0 || cell >= tiles) {
        counts[row] = -1;
        return;
    }
    int begin = offsets[cell], end = cell + 1 == tiles ? size : offsets[cell + 1];
    if (begin < 0 || end < begin || end > size) {
        counts[row] = -2;
        return;
    }
    int count = 0;
    float transmission = 1.f;
    for (int i = begin; i < end; ++i) {
        int id = sorted[i];
        if (id < 0 || id >= points) {
            counts[row] = -3;
            return;
        }
        float dx = uv[2 * id] - (px + .5f);
        float dy = uv[2 * id + 1] - (py + .5f);
        const float *q = conic + 3 * id;
        float sigma = .5f * (q[0] * dx * dx + q[2] * dy * dy) + q[1] * dx * dy;
        float alpha = fminf(.999f, opacity[id] * __expf(-sigma));
        if (sigma < 0.f || alpha < 1.f / 255.f) continue;
        float next = transmission * (1.f - alpha);
        if (next <= .0001f) break;
        if (local[id] >= 0) {
            if (count < limit) {
                int dst = row * limit + count;
                out_ids[dst] = local[id];
                out_alpha[dst] = transmission * alpha;
            }
            ++count;
        }
        transmission = next;
    }
    // Never silently truncate. The caller retries with a wider buffer.
    counts[row] = count;
}
