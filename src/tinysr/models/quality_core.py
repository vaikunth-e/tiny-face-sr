"""Shared correction topology and TensorFlow QAT export without a PyTorch dependency"""


def residual_core(ops, config, low):
    """Share operation boundaries between training and the integer export bridge"""
    feature = ops.conv(low, "input")
    value = feature
    for index in range(config["blocks"]):
        prefix = f"body.{index}"
        branch = ops.conv(value, prefix + ".layers.0", relu=True)
        branch = ops.conv(branch, prefix + ".layers.2")
        branch = ops.scale(branch, 0.1, prefix + ".scaled")
        value = ops.add(value, branch, prefix + ".sum")
    value = ops.add(feature, ops.conv(value, "body_out"), "body_sum")
    for index, factor in enumerate([3] if config["scale"] == 3 else [2, 2, 2]):
        value = ops.shuffle(ops.conv(value, f"upsample.{2 * index}"), factor)
    return ops.conv(value, "output")


def tensorflow_qat_core(config, arrays, ranges, tile):
    """Retain trained fake-quant boundaries and per-channel weight ranges during export"""
    import numpy as np
    import tensorflow as tf

    class Core(tf.Module):
        def __init__(self):
            super().__init__()
            self.infer = tf.function(
                self.forward,
                autograph=False,
                input_signature=[tf.TensorSpec([1, tile, tile, 3], tf.float32)],
            )

        def quantize(self, value, name, order=None):
            record = ranges[name.replace(".", "__")]
            lower, upper = (
                np.asarray(record["lower"], np.float32),
                np.asarray(record["upper"], np.float32),
            )
            if order is not None:
                lower, upper = lower[order], upper[order]
            if record["channels"]:
                return tf.quantization.fake_quant_with_min_max_vars_per_channel(
                    value, lower, upper, narrow_range=True
                )
            return tf.quantization.fake_quant_with_min_max_vars(value, lower, upper)

        def conv(self, value, name, relu=False):
            weight, bias = arrays[name + ".weight"], arrays[name + ".bias"]
            order = None
            if name.startswith("upsample."):
                factor = 3 if config["scale"] == 3 else 2
                order = (
                    np.arange(len(bias))
                    .reshape(config["channels"], factor, factor)
                    .transpose(1, 2, 0)
                    .reshape(-1)
                )
                weight, bias = weight[order], bias[order]
            kernel = self.quantize(
                tf.constant(weight.transpose(2, 3, 1, 0)), name + ".weight", order
            )
            value = tf.nn.bias_add(
                tf.nn.conv2d(value, kernel, 1, "SAME"), tf.constant(bias)
            )
            return self.quantize(tf.nn.relu(value) if relu else value, name)

        def scale(self, value, factor, name):
            return self.quantize(value * factor, name)

        def add(self, left, right, name):
            return self.quantize(left + right, name)

        def shuffle(self, value, factor):
            return tf.nn.depth_to_space(value, factor)

        def forward(self, low):
            return residual_core(self, config, self.quantize(low, "low"))

    return Core()
