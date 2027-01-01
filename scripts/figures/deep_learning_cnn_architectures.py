"""Figures for Deep Learning Fundamentals, chapter 8 (CNN Architectures)."""
from deep_learning_style import *


def blocks():
    fig, axs = plt.subplots(1, 4, figsize=(13, 5.2))
    spec = [('VGG block', [('3 × 3 conv', 'plum'), ('3 × 3 conv', 'plum'), ('2 × 2 pool', 'grey')], None),
            ('Residual block', [('3 × 3 conv', 'plum'), ('3 × 3 conv', 'plum')], 'add'),
            ('Bottleneck block', [('1 × 1 conv, 256 to 64', 'sage'), ('3 × 3 conv, 64', 'plum'), ('1 × 1 conv, 64 to 256', 'sage')], 'add'),
            ('ConvNeXt block', [('7 × 7 depthwise conv', 'cyan'), ('1 × 1 conv, wider', 'sage'), ('1 × 1 conv, back', 'sage')], 'add')]
    for ax, (t, ls, add) in zip(axs, spec):
        ax.set(xlim=(0, 4), ylim=(0, 6.4)); ax.axis('off'); ax.set_title(t, fontsize=12)
        y = .9; x = 1.8 if add else 2
        arrow(ax, (x, .15), (x, y))
        for i, (s, c) in enumerate(ls):
            box(ax, (x - 1.45, y), 2.9, .75, s, TINT[c], fs=10.5); y += .75
            top = y + .55
            if i < len(ls) - 1:
                arrow(ax, (x, y), (x, top)); y = top
        if add:
            arrow(ax, (x, y), (x, 5.15)); ax.add_patch(plt.Circle((x, 5.35), .2, fc='white', ec=INK, lw=1.3)); ax.text(x, 5.34, '+', ha='center', va='center', fontsize=13)
            ax.plot([x, 3.65, 3.65], [.45, .45, 5.35], color=ROSE_T, lw=1.8); arrow(ax, (3.65, 5.35), (x + .21, 5.35), ROSE_T, lw=1.8); arrow(ax, (x, 5.55), (x, 6.2))
        else:
            arrow(ax, (x, y), (x, 6.2))
    save(fig, '20h-network-blocks', 'Building blocks of four CNN families')


# ImageNet top-1 accuracy, parameters (millions) and multiply-adds (billions) of the pretrained weights listed in the torchvision documentation.
MODELS = [('AlexNet', 56.522, 61.1, .71), ('VGG-16', 71.592, 138.4, 15.47), ('GoogLeNet', 69.778, 6.6, 1.5), ('ResNet-18', 69.758, 11.7, 1.81), ('ResNet-50', 76.13, 25.6, 4.09),
          ('ResNet-152', 78.312, 60.2, 11.51), ('MobileNetV2', 71.878, 3.5, .3), ('EfficientNet-B0', 77.692, 5.3, .39), ('EfficientNet-B3', 82.008, 12.2, 1.83), ('ConvNeXt-T', 82.52, 28.6, 4.46)]


def scatter():
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    off = {'VGG-16': (0, 9, 'center'), 'AlexNet': (8, -3, 'left'), 'GoogLeNet': (-8, -4, 'right'), 'ResNet-18': (8, -4, 'left'), 'EfficientNet-B3': (-8, -3, 'right'), 'ConvNeXt-T': (0, 9, 'center')}
    for n, a, p, f in MODELS:
        old = n in ('AlexNet', 'VGG-16', 'GoogLeNet'); res = n.startswith('ResNet'); c = GREY if old else PLUM if res else CYAN_T
        ax.scatter(f, a, color=c, s=55, zorder=3); dx, dy, ha = off.get(n, (8, -3, 'left')); ax.annotate(f'{n}, {p:g}M', (f, a), xytext=(dx, dy), textcoords='offset points', ha=ha, fontsize=9.5, color=MUTED if old else c)
    ax.set_xscale('log'); ax.set(xlabel='billions of multiply-adds per image', ylabel='ImageNet top-1 accuracy (%)', xlim=(.22, 40), ylim=(54, 85.5)); ax.set_xticks([.3, 1, 3, 10, 30], ['0.3', '1', '3', '10', '30'])
    save(fig, '20h-accuracy-and-cost', 'Accuracy, compute and parameters of pretrained CNNs')


if __name__ == '__main__':
    print('two 3x3 at 256:', 2 * 9 * 256 * 256, ' bottleneck:', 256 * 64 + 9 * 64 * 64 + 64 * 256)
    print('3x3 128->256:', 9 * 128 * 256, ' separable:', 9 * 128 + 128 * 256, 'ratio', 9 * 128 * 256 / (9 * 128 + 128 * 256))
    print('7x7x512 flatten to 4096:', 7 * 7 * 512 * 4096 + 4096, ' global pool to 1000:', 512 * 1000 + 1000)
    print('compound scaling 1.2*1.1^2*1.15^2 =', 1.2 * 1.1 ** 2 * 1.15 ** 2)
    blocks(); scatter()
