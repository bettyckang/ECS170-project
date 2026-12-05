'''
Learning curve plots for the report
'''

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

SERIES_1 = '#2a78d6'  # blue
SERIES_2 = '#eb6834'  # orange
SERIES_3 = '#1f9e6e'  # green
MUTED = '#b4b2a9'  # grey, for reference lines
# training / validation / testing nodes keep the same colour in every figure of the report
SET_COLORS = {'train': SERIES_1, 'val': SERIES_2, 'test': SERIES_3}
TEXT = '#0b0b0b'
TEXT_MUTED = '#52514e'
GRID = '#e4e3df'


def style_axis(ax, title, ylabel):
    ax.set_title(title, loc='left', fontsize=11, color=TEXT)
    ax.set_xlabel('Training epoch', color=TEXT_MUTED)
    ax.set_ylabel(ylabel, color=TEXT_MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.tick_params(colors=TEXT_MUTED)
    # epochs are whole numbers, so no 2.5 / 7.5 ticks
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    for side in ['left', 'bottom']:
        ax.spines[side].set_color(GRID)


def mark_best_epoch(ax, best_epoch):
    # early stopping keeps the weights from the epoch with the lowest validation loss
    if best_epoch is not None:
        ax.axvline(best_epoch, color=MUTED, linestyle='--', linewidth=1.2,
                   label='Kept weights (epoch %d)' % best_epoch)


def legend(ax):
    ax.legend(frameon=True, framealpha=0.9, edgecolor='none', loc='best', labelcolor=TEXT, fontsize=8.5)


def plot_learning_curve(history, save_path, title, best_epoch=None):
    # loss and accuracy have different scales, so they get separate panels instead of two y-axes;
    # final values go in the legend so they never collide when lines end close together
    epochs = history['epoch']
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 3.8))
    fig.suptitle(title, x=0.01, ha='left', fontsize=12, color=TEXT)

    ax_loss.plot(epochs, history['train_loss'], color=SET_COLORS['train'], linewidth=2,
                 label='Training nodes (final %.3f)' % history['train_loss'][-1])
    ax_loss.plot(epochs, history['val_loss'], color=SET_COLORS['val'], linewidth=2,
                 label='Validation nodes (final %.3f)' % history['val_loss'][-1])
    for key, name in [('train', 'Training'), ('val', 'Validation'), ('test', 'Testing')]:
        values = history[key + '_accuracy']
        ax_acc.plot(epochs, values, color=SET_COLORS[key], linewidth=2,
                    label='%s nodes (final %.3f)' % (name, values[-1]))
    for ax in (ax_loss, ax_acc):
        mark_best_epoch(ax, best_epoch)
    ax_loss.set_ylim(bottom=0)
    ax_acc.set_ylim(0, 1.02)
    style_axis(ax_loss, 'Loss', 'Cross-entropy loss')
    style_axis(ax_acc, 'Accuracy', 'Accuracy')
    legend(ax_loss)
    legend(ax_acc)

    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    print('saved learning curve to', save_path)


def plot_loss_panels(panels, save_path):
    '''
    one panel per dataset with its training and validation loss per epoch.
    panels: list of (panel title, history, best epoch) triples
    '''
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.6))
    axes = [axes] if len(panels) == 1 else axes
    for ax, (title, history, best_epoch) in zip(axes, panels):
        ax.plot(history['epoch'], history['train_loss'], color=SET_COLORS['train'], linewidth=2,
                label='Training (final %.3f)' % history['train_loss'][-1])
        ax.plot(history['epoch'], history['val_loss'], color=SET_COLORS['val'], linewidth=2,
                label='Validation (final %.3f)' % history['val_loss'][-1])
        mark_best_epoch(ax, best_epoch)
        ax.set_ylim(bottom=0)
        style_axis(ax, title, 'Cross-entropy loss')
        legend(ax)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    print('saved loss panels to', save_path)


def plot_line_comparison(panels, save_path, key='train_loss', ylabel='Training loss'):
    '''
    one panel per dataset, one line per model variant (for example per number of layers).
    panels: list of (panel title, {variant name: history}) pairs
    '''
    colors = [MUTED, SERIES_1, SERIES_2, SERIES_3, '#7a5cc7']
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.6))
    axes = [axes] if len(panels) == 1 else axes
    for ax, (title, histories) in zip(axes, panels):
        for k, (name, history) in enumerate(histories.items()):
            ax.plot(history['epoch'], history[key], color=colors[k % len(colors)], linewidth=2,
                    label='%s (final %.3f)' % (name, history[key][-1]))
        if 'loss' in key:
            ax.set_ylim(bottom=0)
        style_axis(ax, title, ylabel)
        legend(ax)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    print('saved comparison to', save_path)
