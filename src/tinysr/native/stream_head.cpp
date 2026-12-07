// portable integer reference for row-streamed enlargement, not a CMSIS-NN speed claim
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

struct Layer {
    const int8_t* weights;
    const int32_t* bias;
    const int32_t* multipliers;
    const int32_t* shifts;
    int input_channels, filters, input_zero, output_zero, factor, single_rounding;
};

static int32_t high_mul(int32_t a, int32_t b) {
    if (a == INT32_MIN && b == INT32_MIN) return INT32_MAX;
    int64_t product = int64_t(a) * b;
    int64_t nudge = product >= 0 ? (int64_t(1) << 30) : 1 - (int64_t(1) << 30);
    return int32_t((product + nudge) / (int64_t(1) << 31));
}

static int32_t requantize(int32_t value, int32_t multiplier, int shift, bool single) {
    if (single) {
        int bits = 31 - shift;
        return int32_t(std::clamp((int64_t(value) * multiplier + (int64_t(1) << (bits - 1))) >> bits, int64_t(INT32_MIN), int64_t(INT32_MAX)));
    }
    int left = std::max(shift, 0), right = std::max(-shift, 0);
    int64_t enlarged = int64_t(value) * (int64_t(1) << left);
    if (enlarged < INT32_MIN || enlarged > INT32_MAX || right > 31)
        throw std::overflow_error("unsupported accumulator range");
    int32_t scaled = high_mul(int32_t(enlarged), multiplier);
    if (!right) return scaled;
    uint32_t mask = (uint32_t(1) << right) - 1;
    int32_t remainder = uint32_t(scaled) & mask;
    int32_t threshold = int32_t(mask >> 1) + (scaled < 0);
    return (scaled >> right) + (remainder > threshold);
}

class Rows {
public:
    Rows* parent;
    const int8_t* source;
    Layer layer;
    int in_h, in_w, height, width, channels, group, generated = -1, conv_tag = -1;
    std::vector<int8_t> ring, convolution;
    uint64_t macs = 0, convolution_rows = 0;

    Rows(Rows* previous, const int8_t* input, int h, int w, Layer spec, int grouping)
        : parent(previous), source(input), layer(spec), in_h(h), in_w(w),
          height(h * spec.factor), width(w * spec.factor),
          channels(spec.filters / (spec.factor * spec.factor)), group(grouping),
          ring(size_t(3) * width * channels), convolution(size_t(w) * spec.filters) {}

    const int8_t* get(int y) {
        if (y < 0 || y >= height) return nullptr;
        if (y <= generated - 3) throw std::logic_error("row lifetime exceeded");
        while (generated < y) produce(++generated);
        return ring.data() + size_t(y % 3) * width * channels;
    }

    void produce(int y) {
        int cy = y / layer.factor;
        if (cy != conv_tag) {
            const int8_t* inputs[3];
            for (int ky = 0; ky < 3; ++ky) {
                int iy = cy + ky - 1;
                inputs[ky] = parent ? parent->get(iy) :
                    (iy < 0 || iy >= in_h ? nullptr : source + size_t(iy) * in_w * layer.input_channels);
            }
            // every output group retains all input channels and requantizes only the complete sum
            for (int first = 0; first < layer.filters; first += group)
                for (int x = 0; x < in_w; ++x)
                    for (int c = first; c < std::min(first + group, layer.filters); ++c) {
                        int64_t total = layer.bias[c];
                        for (int ky = 0; ky < 3; ++ky) {
                            if (!inputs[ky]) continue;
                            for (int kx = 0; kx < 3; ++kx) {
                                int ix = x + kx - 1;
                                if (ix < 0 || ix >= in_w) continue;
                                auto values = inputs[ky] + size_t(ix) * layer.input_channels;
                                auto weights = layer.weights + ((size_t(c) * 3 + ky) * 3 + kx) * layer.input_channels;
                                for (int ic = 0; ic < layer.input_channels; ++ic)
                                    total += (int(values[ic]) - layer.input_zero) * int(weights[ic]);
                                macs += layer.input_channels;
                            }
                        }
                        if (total < INT32_MIN || total > INT32_MAX)
                            throw std::overflow_error("convolution accumulator overflow");
                        int32_t q = requantize(int32_t(total), layer.multipliers[c], layer.shifts[c], layer.single_rounding);
                        convolution[size_t(x) * layer.filters + c] = int8_t(
                            std::clamp(int64_t(q) + layer.output_zero, int64_t(-128), int64_t(127)));
                    }
            conv_tag = cy;
            ++convolution_rows;
        }
        auto destination = ring.data() + size_t(y % 3) * width * channels;
        for (int x = 0; x < width; ++x)
            for (int c = 0; c < channels; ++c) {
                int phase = (y % layer.factor) * layer.factor + x % layer.factor;
                destination[size_t(x) * channels + c] = convolution[
                    size_t(x / layer.factor) * layer.filters + phase * channels + c];
            }
    }
};

extern "C" int tinysr_stream(const int8_t* input, int h, int w, const Layer* specs,
                             int group, int8_t* output, uint64_t* statistics) {
    if (!input || !output || !statistics || h < 1 || w < 1 || group < 1) return 1;
    try {
        // RAII owns every row buffer, including when a numerical check refuses execution
        std::vector<Rows> owned;
        owned.reserve(4);
        for (int i = 0; i < 4; ++i) {
            if (specs[i].factor != (i == 3 ? 1 : 2) || specs[i].filters % (specs[i].factor * specs[i].factor)) return 2;
            if (i && specs[i].input_channels != owned.back().channels) return 2;
            Rows* previous = i ? &owned.back() : nullptr;
            owned.emplace_back(previous, input, i ? previous->height : h,
                               i ? previous->width : w, specs[i], group);
        }
        if (owned.back().channels != 3) return 2;
        Rows& last = owned.back();
        for (int y = 0; y < last.height; ++y) {
            auto row = last.get(y);
            std::copy(row, row + last.width * 3, output + size_t(y) * last.width * 3);
        }
        statistics[0] = statistics[1] = 0;
        for (int i = 0; i < 4; ++i) {
            statistics[0] += owned[i].ring.capacity() + owned[i].convolution.capacity();
            statistics[1] += owned[i].macs;
            statistics[2 + i] = owned[i].convolution_rows;
        }
        return 0;
    } catch (...) { return 3; }
}
