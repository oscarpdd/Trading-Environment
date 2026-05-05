from datetime import datetime as date
import matplotlib.pyplot as plt
import numpy as np
import yaml
import os


# prints formatted price
def format_price(n, decimals=True):
    if decimals:
        return ("-$" if n < 0 else "$") + "{0:,.2f}".format(abs(n))
    else:
        return ("-$" if n < 0 else "$") + "{0:,.0f}".format(abs(n))


def get_time():
    actual_time = date.now()
    return str(actual_time).split('.')[0]


def save_revenue_figure(save_path, episode, dates, revenues, total_reward, initial_time, final_time, is_training=True):
    fig = plt.figure()
    fig.figsize = (10.8, 7.20)
    if is_training:
        title = 'Revenue of the agent over train set. Final Revenue: {0:.2f}%'
    else:
        title = 'Revenue of the agent over dev set. Final Revenue: {0:.2f}%'
    title += '\nTotal Reward: {1:4.8f}\nAverage Reward per step: {2:4.8f}'
    avg_reward_per_step = np.mean(total_reward) / len(revenues)
    fig.suptitle(title.format(100 * revenues[-1], np.mean(total_reward), avg_reward_per_step), fontsize=10)
    plt.grid('on')
    plt.tick_params(axis="x", labelsize=6)
    plt.tick_params(axis="y", labelsize=6)
    plt.xlim((dates[0], dates[-1]))
    plt.ylim((-1, max([2, max(revenues)])))
    new_dates = dates[initial_time:final_time + 1]
    plt.plot(new_dates, revenues, 'b')
    ax = plt.gca()
    for label in ax.xaxis.get_ticklabels():
        label.set_horizontalalignment('right')
        label.set_rotation(40)
    if is_training:
        fig_filename = 'train_mean_revenues_episode_{0}.png'.format(episode)
    else:
        fig_filename = 'test_mean_revenues_episode_{}.png'.format(episode)
    plt.savefig(os.path.join(save_path, fig_filename))
    plt.close(fig)


def save_loss_summary(save_path, loss_summary, last_revenue, total_reward, total_reward_companies,
                      plot_steps=200, plot_every_steps=1, beta=0.95):
    losses_keys = list(loss_summary.keys()) + ['Revenue', 'Total Reward']
    if os.path.exists(os.path.join(save_path, 'losses.yml')):
        with open(os.path.join(save_path, 'losses.yml'), 'r') as file:
            losses_summary = yaml.load(file, Loader=yaml.Loader)
    else:
        losses_summary = {}
        for losses in losses_keys + list(total_reward_companies.keys()):
            losses_summary[losses] = []
    for losses in loss_summary.keys():
        losses_summary[losses].append(float(loss_summary[losses][-1]))
    losses_summary['Revenue'].append(float(last_revenue))
    losses_summary['Total Reward'].append(float(total_reward))
    for company in total_reward_companies.keys():
        losses_summary[company].append(float(total_reward_companies[company]))
    with open(os.path.join(save_path, 'losses.yml'), 'w') as file:
        yaml.dump(losses_summary, file, Dumper=yaml.Dumper)
    if len(losses_summary['Mean Squared Error']) % plot_every_steps == 0:
        for loss in losses_summary.keys():
            avg_loss, avg_losses = 0, []
            for value in losses_summary[loss]:
                avg_loss = beta * avg_loss + (1 - beta) * value
                avg_losses.append(avg_loss)
            if len(losses_summary[loss]) <= plot_steps:
                episodes = range(1, len(losses_summary[loss]) + 1)
            else:
                episodes = range(len(losses_summary[loss]) - plot_steps + 1, len(losses_summary[loss]) + 1)
            fig = plt.figure()
            fig.figsize = (10.8, 7.20)
            if loss not in losses_keys:
                fig.suptitle('{} Total Reward over episodes'.format(loss))
            else:
                fig.suptitle('{} over episodes'.format(loss))
            line_width = 1
            plt.grid('on')
            plt.tick_params(axis="x", labelsize=6)
            plt.tick_params(axis="y", labelsize=6)
            if len(losses_summary[loss]) <= plot_steps:
                plt.plot(episodes, losses_summary[loss], '-b', linewidth=line_width)
                plt.plot(episodes, avg_losses, '-r', linewidth=line_width)
                plt.xlim((1, len(losses_summary[loss])))
            else:
                plt.plot(episodes, losses_summary[loss][-plot_steps::], '-b', linewidth=line_width)
                plt.plot(episodes, avg_losses[-plot_steps::], '-r', linewidth=line_width)
                plt.xlim((len(losses_summary[loss]) - plot_steps + 1, len(losses_summary[loss])))
            plt.legend(['Data', 'EMA'])
            plt.xlabel('Episode')
            fig_filename = 'train_losses_{0}.png'.format(loss)
            plt.savefig(os.path.join(save_path, fig_filename))
            plt.close(fig)
