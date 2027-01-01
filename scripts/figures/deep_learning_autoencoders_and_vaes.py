"""Figures for Deep Learning Fundamentals, chapter 15 (Autoencoders and VAEs)."""
from deep_learning_style import *


def train(vae, k=2, beta=1., seed=0, steps=5000):
    X, y = digits(); X = X.flatten(1); torch.manual_seed(seed); E = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 2 * k)); D = nn.Sequential(nn.Linear(k, 128), nn.ReLU(), nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 64), nn.Sigmoid()); opt = torch.optim.Adam([*E.parameters(), *D.parameters()], 1e-3); s2 = .02
    for _ in range(steps):
        x = X[torch.randint(1400, (100,))]; mu, lv = E(x).chunk(2, 1); z = mu + torch.randn_like(mu) * (lv / 2).exp() if vae else mu; rec = ((D(z) - x) ** 2).sum(1) / (2 * s2); kl = .5 * (mu ** 2 + lv.exp() - 1 - lv).sum(1) if vae else 0 * rec; loss = (rec + beta * kl).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): mu, lv = E(X).chunk(2, 1); err = ((D(mu[1400:]) - X[1400:]) ** 2).mean().item(); K = (.5 * (mu ** 2 + lv.exp() - 1 - lv)).mean(0)
    return mu.numpy(), y.numpy(), D, err, K.numpy()


def classifier():
    X, y = digits(); X = X.flatten(1); torch.manual_seed(0); m = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10)); o = torch.optim.Adam(m.parameters(), 1e-3)
    for _ in range(1000): i = torch.randint(1400, (64,)); o.zero_grad(); CE(m(X[i]), y[i]).backward(); o.step()
    return m


def main():
    X, _ = digits(); print('predicting the mean image, mse', ((X[1400:] - X[:1400].mean(0)) ** 2).mean().item())
    A, B = train(False), train(True); fig, axs = plt.subplots(1, 2, figsize=(11, 4.9)); cols = TEN
    for ax, (mu, y, D, err, K), t in zip(axs, (A, B), ('Autoencoder', 'VAE')):
        print(t, 'test mse %.4f' % err, 'code std', mu.std(0).round(2), 'range', mu.min(0).round(1), mu.max(0).round(1), 'KL', K.round(2))
        for c in range(10): ax.scatter(*mu[y == c].T, s=7, color=cols[c], alpha=.5); m = np.median(mu[y == c], 0); ax.text(*m, str(c), weight='bold', fontsize=12, ha='center', va='center', bbox=dict(fc='white', ec=cols[c], boxstyle='circle,pad=.15'))
        ax.set(title=t, xlabel='code 1', ylabel='code 2')
    save(fig, '20o-latent-spaces', 'Two-number codes for handwritten digits')
    clf = classifier(); g = np.linspace(-2, 2, 10); fig, axs = plt.subplots(1, 2, figsize=(10, 5.2))
    for ax, (mu, y, D, err, K), t in zip(axs, (A, B), ('Autoencoder', 'VAE')):
        with torch.no_grad():
            z = torch.tensor([[a, b] for b in g[::-1] for a in g], dtype=torch.float32); im = nn.functional.pad(D(z).reshape(10, 10, 8, 8), (1, 1, 1, 1)).permute(0, 2, 1, 3).reshape(100, 100); ax.imshow(im, cmap='Purples', vmin=0, vmax=1)
            torch.manual_seed(1); s = D(torch.randn(2000, 2)); p = torch.softmax(clf(s), 1).max(1).values; d = torch.cdist(s, X[:1400].flatten(1)).min(1).values; print(t, 'samples from N(0,1): classifier confident >.9', (p > .9).float().mean().item(), 'mean distance to nearest training digit', d.mean().item())
        ax.set(title=t, xticks=[], yticks=[])
    save(fig, '20o-decoded-grid', 'Codes between −2 and 2 turned back into images')
    R = run_jobs([(tab, (k, b)) for k, b in ((2, 1.), (8, 1.), (8, 4.), (8, 20.))], 4)
    for r in R: print(r)


def tab(k, b): r = train(True, k, b, 0, 4000); return dict(k=k, beta=b, mse=round(r[3], 4), kl=r[4].round(2).tolist(), used=int((r[4] > .05).sum()))


if __name__ == '__main__': main()
