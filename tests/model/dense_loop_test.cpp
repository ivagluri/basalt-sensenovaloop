// A whole-stack loop and a repeated middle range must preserve the stored weights' order and mixer kinds.
#include "basalt/dense/model.hpp"

int main() {
    using namespace basalt::dense;
    Geometry full;
    full.kinds.assign(22, Mixer::Attention);
    full.repeat_layers(0, 22, 2);
    if (full.n_layers != 44 || full.kinds.size() != 44 || full.physical.size() != 44) return 1;
    for (int i = 0; i < 44; ++i)
        if (full.layer_of(i) != i % 22 || full.kinds[(size_t) i] != Mixer::Attention) return 2;

    Geometry middle;
    middle.kinds = {Mixer::Attention, Mixer::Gdn, Mixer::Attention, Mixer::Gdn};
    const auto stored = middle.kinds;
    middle.repeat_layers(1, 3, 3);
    if (middle.physical != std::vector<int>{0, 1, 2, 1, 2, 1, 2, 3} || middle.n_layers != 8 || middle.kinds.size() != 8)
        return 3;
    for (int i = 0; i < middle.n_layers; ++i)
        if (middle.kinds[(size_t) i] != stored[(size_t) middle.layer_of(i)]) return 4;
    return 0;
}
