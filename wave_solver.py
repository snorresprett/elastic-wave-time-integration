"""Felles numerisk implementering for de fire notebookene.
Romoperatorer og SPRK-koeffisienter fra eksisterende Homogeneous_norsk(1).ipynb.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.signal import correlate, correlation_lags
import pandas as pd
from time import perf_counter

METHODS = ['Leapfrog', 'Heun', 'SPRK2', 'OPT SPRK2',
           'SPRK3', 'OPT SPRK3', 'SPRK4', 'OPT SPRK4']
TOLERANCES = {"5% / 5 deg": (0.05, 5.0), "1% / 1 deg": (0.01, 1.0)}
MAX_STEPS = 600_000
COARSE_TRIALS = 8
REFINEMENTS = 3
RHO = 1000.0
S0 = 1.0

colors = dict(zip(METHODS, ['black', 'grey', 'tab:blue', 'tab:blue',
                           'tab:orange', 'tab:orange', 'tab:green', 'tab:green']))

def plot_method(ax, x, y, method, **kwargs):
    ls = '-'
    if method.startswith('OPT'):
        ls = '--'
    if method == 'Heun':
        ls = ':'
    ax.plot(x, y, color=colors[method], linestyle=ls, label=method, **kwargs)

# Koordinatene måles relativt til kilden ved x = 0.
def make_model(dx, distances, c2=2000., interface=3750., padding=3000.):
    c1 = 2000.
    distances = np.asarray(distances)
    if not np.allclose(distances/dx, np.round(distances/dx)):
        raise ValueError("Receiver must be on a stress point")
    n = int(np.ceil((max(distances) + padding)/dx))
    x = np.arange(-n, n+1)*dx
    rho = np.full(len(x)-1, RHO)
    kappa = RHO*np.where(x < interface, c1, c2)**2
    if c2 != c1:
        # Andel av stresscellen til venstre for materialovergangen.
        # Gir vanlig stiffness i hele celler og harmonisk snitt ved grensen.
        left_fraction = np.clip((interface - (x-dx/2))/dx, 0, 1)
        kappa = 1/(left_fraction/(RHO*c1**2)
                   + (1-left_fraction)/(RHO*c2**2))
    receivers = n + np.round(distances/dx).astype(int)
    return dict(dx=dx, x=x, rho=rho, kappa=kappa, source=n,
                receivers=receivers, c1=c1, c2=c2, interface=interface)

# Fjerdeordens romderiverte med ghost points ved randene.
def dsigma_dx(sigma, dx):
    ds = np.zeros(len(sigma)-1)
    ds[1:-1] = (9/8*(sigma[2:-1]-sigma[1:-2])
                - (sigma[3:]-sigma[:-3])/24)/dx
    ds[0] = (9/8*(sigma[1]-sigma[0]) - (sigma[2]+sigma[1])/24)/dx
    ds[-1] = (9/8*(sigma[-1]-sigma[-2]) + (sigma[-2]+sigma[-3])/24)/dx
    return ds

def dv_dx(v, dx):
    dv = np.zeros(len(v)+1)
    dv[2:-2] = (9/8*(v[2:-1]-v[1:-2]) - (v[3:]-v[:-3])/24)/dx
    dv[1] = (9/8*(v[1]-v[0]) - (v[2]-v[0])/24)/dx
    dv[-2] = (9/8*(v[-1]-v[-2]) - (v[-1]-v[-3])/24)/dx
    return dv

def ricker(t, fp, tp):
    a = np.pi*fp*(t-tp)
    return (1-2*a*a)*np.exp(-a*a)

def primitive(t, fp, tp):
    return (t-tp)*np.exp(-(np.pi*fp*(t-tp))**2)

a = 1/np.sqrt(2)
tau = 2**(1/3) + 2**(-1/3)
coefficients = {
    'Leapfrog': ([0.5, 0.5], [1., 0.]),  # synkronisert velocity-Verlet
    'SPRK2': ([0., 1.], [0.5, 0.5]),
    'OPT SPRK2': ([1-a, a], [a, 1-a]),
    'SPRK3': ([7/24, 3/4, -1/24], [2/3, -2/3, 1.]),
    'OPT SPRK3': ([0.46329510533007323, -0.09414279831674241, 0.6308476929866692],
                  [-0.3544544907366482, 1.0941427983167424, 0.2603116924199058]),
    'SPRK4': ([0., (2+tau)/3, -(1+2*tau)/3, (2+tau)/3],
              [(2+tau)/6, (1-tau)/6, (1-tau)/6, (2+tau)/6]),
    'OPT SPRK4': ([0.26334344733926834, -0.04864313400799458,
                   0.41264784985125136, 0.372651836817475],
                  [-0.359822661330103, 0.751399209882664,
                   0.4695861925037853, 0.13883725894365406])
}

# Kilde i stressligningen for Heun og RK4-referansen.
def rhs(v, sigma, model, source_value):
    F = dsigma_dx(sigma, model['dx'])/model['rho']
    G = model['kappa']*dv_dx(v, model['dx'])
    G[model['source']] += source_value
    return F, G


def heun(v, sigma, dt, model, s0, s1):
    F1, G1 = rhs(v, sigma, model, s0)
    F2, G2 = rhs(v+dt*F1, sigma+dt*G1, model, s1)
    return v+dt/2*(F1+F2), sigma+dt/2*(G1+G2)


def rk4(v, sigma, dt, model, s0, sm, s1):
    F1, G1 = rhs(v, sigma, model, s0)
    F2, G2 = rhs(v+dt/2*F1, sigma+dt/2*G1, model, sm)
    F3, G3 = rhs(v+dt/2*F2, sigma+dt/2*G2, model, sm)
    F4, G4 = rhs(v+dt*F3, sigma+dt*G3, model, s1)
    return (v+dt/6*(F1+2*F2+2*F3+F4),
            sigma+dt/6*(G1+2*G2+2*G3+G4))

def energy(v, sigma, model):
    return model['dx']/2*(np.sum(model['rho']*v**2)
                         + np.sum(sigma**2/model['kappa']))

def simulate(model, method, fp, tp, T, n_steps, strength=S0,
             initial=None, record_energy=False):
    start = perf_counter()
    dx, rho, kappa = model['dx'], model['rho'], model['kappa']
    source, receivers = model['source'], model['receivers']
    dt = T/n_steps
    t = np.linspace(0, T, n_steps+1)
    v, sigma = np.zeros(len(rho)), np.zeros(len(kappa))
    if initial is not None:
        v, sigma = initial[0].copy(), initial[1].copy()
    sigma[[0,-1]] = 0
    trace = np.zeros((n_steps+1, len(receivers)))
    trace[0] = sigma[receivers]
    E = [energy(v, sigma, model)] if record_energy else []
    F, G = None, None
    work = 0
    # Gjenbruker F og G så lenge feltet de avhenger av er uendret.
    # Forhåndsberegner Ricker-integralene for alle stress-delsteg.
    if method in coefficients:
        c, d = coefficients[method]
        stage_times = t[:-1, None] + dt*np.r_[0, np.cumsum(d)]
        increments = strength/dx*np.diff(primitive(stage_times, fp, tp), axis=1)
    else:
        source_values = strength/dx*ricker(t, fp, tp)
        if method == 'RK4':
            source_mid = strength/dx*ricker(t[:-1]+dt/2, fp, tp)
    guard = 1e6*max(abs(strength)/model['c1'], np.max(abs(sigma)),
                    np.max(abs(v))*RHO*max(model['c1'],model['c2']), 1e-12)
    with np.errstate(over='ignore', invalid='ignore'):
        for n in range(n_steps):
            if method == 'Heun':
                v, sigma = heun(v, sigma, dt, model, source_values[n], source_values[n+1])
                work += 4
            elif method == 'RK4':
                v, sigma = rk4(v, sigma, dt, model, source_values[n], source_mid[n], source_values[n+1])
                work += 8
            else:
                for j in range(len(c)):
                    if c[j] != 0:
                        if F is None:
                            F = dsigma_dx(sigma, dx)/rho
                            work += 1
                        v += c[j]*dt*F
                        G = None
                    if d[j] != 0:
                        if G is None:
                            G = kappa*dv_dx(v, dx)
                            work += 1
                        sigma += d[j]*dt*G
                        sigma[source] += increments[n,j]
                        F = None
            trace[n+1] = sigma[receivers]
            if record_energy:
                E.append(energy(v, sigma, model))
            # Avbryter ved kraftig vekst eller overflow, ikke et stabilitetskriterium.
            if record_energy or (n+1)%100 == 0 or n+1 == n_steps:
                if (not np.all(np.isfinite(sigma)) or not np.all(np.isfinite(v))
                    or np.max(abs(sigma)) > guard
                    or np.max(abs(v))*RHO*max(model['c1'],model['c2']) > guard):
                    return dict(ok=False, t=t[:len(E)-1], E=np.asarray(E[:-1]), dt=dt,
                                n=n+1, work=work, seconds=perf_counter()-start)
    return dict(ok=True, t=t, trace=trace, v=v, sigma=sigma, E=np.asarray(E),
                dt=dt, work=work, seconds=perf_counter()-start, n=n_steps)

# Harmonisk oscillator med dimensjonsløst tidssteg z = omega*dt.
def amplification(z, method):
    if method == 'Heun':
        return np.array([[1-z*z/2, z], [-z, 1-z*z/2]])
    M = np.eye(2)
    for c, d in zip(*coefficients[method]):
        M = np.array([[1, c*z], [-d*z, 1-c*d*z*z]]) @ M
    return M

# Finner første kryssing av |trace(M)| = 2 ved søk og halvering.
def critical_z(method):
    if method == 'Heun':
        return 0.0
    for z in np.arange(0.001, 4, 0.001):
        if abs(np.trace(amplification(z, method))) > 2+1e-10:
            lo, hi = z-0.001, z
            for i in range(35):
                mid = (lo+hi)/2
                if abs(np.trace(amplification(mid, method))) > 2:
                    hi = mid
                else:
                    lo = mid
            return (lo+hi)/2
    raise ValueError('Stability boundary not found')

Z_LIMIT = {m: critical_z(m) for m in METHODS}
# Fourier-grensen er også konservativ for denne
# heterogene modellen med konstant tetthet når c_max brukes.
def omega_bound(model):
    return 7*max(model['c1'], model['c2'])/(3*model['dx'])

# En ankomst beskrives med mottakerindeks, gangtid og navn.
def events(model):
    c1, c2, I = model['c1'], model['c2'], model['interface']
    result = []
    for j, x in enumerate(model['x'][model['receivers']]):
        if c1 == c2 or x < I:
            result.append((j, x/c1, 'direct'))
            if c1 != c2:
                result.append((j, (2*I-x)/c1, 'reflected'))
        else:
            result.append((j, I/c1+(x-I)/c2, 'transmitted'))
    return result


# ------------------------------------------------------------------
# Forsøksoppsett, referanser og feilmål
# ------------------------------------------------------------------

def boundary_arrival(model, receiver):
    """Første mulige refleksjon fra venstre eller høyre ytterrand."""
    c1, c2 = model['c1'], model['c2']
    I, H = model['interface'], model['x'][-1]
    x = model['x'][model['receivers'][receiver]]
    if c1 == c2:
        return min((2*H+x)/c1, (2*H-x)/c1)
    if x < I:
        left = (2*H+x)/c1
        right = (2*I-x)/c1+2*(H-I)/c2
    else:
        left = (2*H+I)/c1+(x-I)/c2
        right = I/c1+(2*H-I-x)/c2
    return min(left, right)


def make_case(dx, fp, distances, c2=2000., T=None, padding=3000.):
    # Samme fysiske oppsett som i kapittel 3. Ekstra tid etter bølgeankomsten
    # fanger opp mer av bølgehalen. Oppgitt sluttid holdes fast.
    if c2 != 2000.:
        padding = max(padding, 3750.+3000.-max(distances))
    model = make_model(dx, distances, c2=c2, padding=padding)
    ev = events(model)
    tp = 1.2/fp
    latest = max(e[1] for e in ev)
    if T is None:
        T = latest+4*tp+0.1
    if T < latest+2*tp-1e-12:
        raise ValueError('Simulation ends before the main wavelet')
    # Øker domenet hvis en ytterrand kan påvirke en mottaker før T.
    first = min(boundary_arrival(model, j) for j in range(len(distances)))
    if first <= T+0.1:
        padding += max(2000., c2)*(T+0.1-first)/2+2*dx
        model = make_model(dx, distances, c2=c2, padding=padding)
    assert min(boundary_arrival(model,j) for j in range(len(distances))) > T
    # Vinduene starter ved t=0 eller midt mellom to ankomsttopper.
    # Siste vindu slutter ved T. Samme vindu brukes for begge referanser.
    windows = []
    for j, travel, name in ev:
        start, end = 0., T
        for j2, other, name2 in ev:
            if j2 != j or name2 == name:
                continue
            middle = (travel+other)/2+tp
            if other < travel:
                start = max(start, middle)
            else:
                end = min(end, middle)
        # Minst 200 samplinger per periode. CubicSpline gir felles tidsakse.
        n = max(401, int(np.ceil((end-start)*200*fp))+1)
        windows.append(np.linspace(start,end,n))
    return dict(model=model, fp=fp, tp=tp, T=T, ev=ev, windows=windows)


def waveforms(run, case):
    result = []
    for event, ts in zip(case['ev'], case['windows']):
        j = event[0]
        result.append(CubicSpline(run['t'], run['trace'][:,j])(ts))
    return result


def analytical(case):
    model = case['model']
    # Konstant tetthet: Z2/Z1 = c2/c1.
    R = (model['c2']-model['c1'])/(model['c2']+model['c1'])
    factors = {'direct':1., 'reflected':R, 'transmitted':1+R}
    result = []
    for event, ts in zip(case['ev'], case['windows']):
        # Summen av alle fysiske ankomster ved mottakeren.
        # Dette inkluderer små bølgehaler fra nabohendelser.
        stress = np.zeros(len(ts))
        for j, travel, name in case['ev']:
            if j == event[0]:
                t = ts-travel
                stress += S0/(2*model['c1'])*factors[name]*np.where(
                    t>=0, ricker(t,case['fp'],case['tp']),0.)
        result.append(stress)
    return result


def errors(num, ref, fp, sample_dt):
    # Positiv tidsforskyvning betyr at den numeriske bølgen kommer senere.
    l2 = np.linalg.norm(num-ref)/np.linalg.norm(ref)
    amp = abs(np.max(abs(num))/np.max(abs(ref))-1)
    corr = correlate(num, ref, mode='full')
    lags = correlation_lags(len(num), len(ref), mode='full')
    ids = np.where(abs(lags*sample_dt)<=0.5/fp)[0]
    k = ids[np.argmax(corr[ids])]
    fraction = 0.
    if ids[0]<k<ids[-1]:
        a,b,c = corr[k-1:k+2]
        if a-2*b+c != 0:
            fraction = 0.5*(a-c)/(a-2*b+c)
    phase = 360*fp*(lags[k]+fraction)*sample_dt
    return l2, phase, amp


def error_table(num, ref, case):
    result = []
    for a,b,t in zip(num,ref,case['windows']):
        result.append(errors(a,b,case['fp'],t[1]-t[0]))
    return np.array(result)


def reference(case):
    model, fp, T = case['model'], case['fp'], case['T']
    n = int(np.ceil(T/min(0.2*model['dx']/max(model['c1'],model['c2']),1/(40*fp))))
    coarse = simulate(model,'RK4',fp,case['tp'],T,n)
    if not coarse['ok']:
        raise RuntimeError('Initial RK4 reference failed')
    for i in range(5):
        n *= 2
        fine = simulate(model,'RK4',fp,case['tp'],T,n)
        if not fine['ok']:
            raise RuntimeError('Refined RK4 reference failed')
        ref = waveforms(fine,case)
        diff = error_table(waveforms(coarse,case),ref,case)
        if (np.max(diff[:,0])<=5e-4 and np.max(abs(diff[:,1]))<=0.05
                and np.max(diff[:,2])<=5e-4):
            case['ref'] = ref
            case['exact'] = analytical(case)
            case['ref_dt'] = fine['dt']
            case['ref_diff'] = max_errors(diff)
            case['spatial_error'] = error_table(ref,case['exact'],case)
            return case
        coarse = fine
    raise RuntimeError('RK4 reference failed the step-halving test')


def max_errors(err):
    return np.max(abs(err),axis=0)


def event_name(case, i):
    j, travel, name = case['ev'][i]
    x = case['model']['x'][case['model']['receivers'][j]]/1000
    return f'{name.capitalize()}, {x:g} km'


def reference_summary(case):
    result = []
    for i, ts in enumerate(case['windows']):
        e = case['spatial_error'][i]
        # Viser om bølgehalen fortsatt er stor ved slutten av siste vindu.
        peak = np.max(abs(case['ref'][i]))
        end_window = ts>=ts[-1]-0.2/case['fp']
        tail = 100*np.max(abs(case['ref'][i][end_window]))/peak
        result.append({'Event':event_name(case,i), 'dx (m)':case['model']['dx'],
                       'T (s)':case['T'], 'L (km)':2*case['model']['x'][-1]/1000,
                       'RK4 dt (ms)':1000*case['ref_dt'],
                       'RK4 halving L2 (%)':100*case['ref_diff'][0],
                       'L2 (%)':100*e[0], 'Phase (deg)':e[1], 'Amplitude (%)':100*e[2],
                       'Numerical peak coefficient':2*case['model']['c1']*peak/S0,
                       'Analytical peak coefficient':2*case['model']['c1']*np.max(abs(case['exact'][i]))/S0,
                       'End-window / peak (%)':tail})
    return pd.DataFrame(result)


def plot_reference(case, title=''):
    fig, axes = plt.subplots(1,len(case['ev']),figsize=(5*len(case['ev']),3.2),squeeze=False)
    for i, ax in enumerate(axes[0]):
        travel = case['ev'][i][1]
        t = case['windows'][i]-travel-case['tp']
        ax.plot(t,case['exact'][i],label='Analytical',color='black',linestyle='--')
        ax.plot(t,case['ref'][i],label='RK4',color='tab:blue')
        ax.set(xlabel='Time relative to arrival peak (s)',ylabel='Stress (Pa)',title=event_name(case,i))
        # Zoom for figur, ikke for feilberegning. Hele vinduet brukes i feilmålet.
        ax.set_xlim(max(t[0],-2*case['tp']),min(t[-1],4*case['tp']))
        ax.grid(alpha=.25)
    axes[0,0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


# ------------------------------------------------------------------
# Samme søk og kostnadsmåling i alle eksperimentene
# ------------------------------------------------------------------

def start_steps(case, method):
    # 95 % av konservativ stabilitetsgrense. Heun har ikke positiv
    # imaginær-akse-stabilitet; Leapfrog-grensen er bare startpunkt for søket.
    z = Z_LIMIT[method]
    if method == 'Heun':
        z = Z_LIMIT['Leapfrog']
    T, fp = case['T'],case['fp']
    dt = min(0.95*z/omega_bound(case['model']),1/(8*fp))
    return int(np.ceil(T/dt))


def evaluate(case, method, n):
    run = simulate(case['model'],method,case['fp'],case['tp'],case['T'],n)
    row = {'n':n,'dt':case['T']/n,'ok':run['ok'],'work':np.nan,'seconds':np.nan}
    if run['ok']:
        num = waveforms(run,case)
        row['event_temporal'] = error_table(num,case['ref'],case)
        row['event_total'] = error_table(num,case['exact'],case)
        row['temporal'] = max_errors(row['event_temporal'])
        row['total'] = max_errors(row['event_total'])
        row['work'] = run['work']
        row['seconds'] = run['seconds']
    else:
        row['temporal'] = np.full(3,np.inf)
        row['total'] = np.full(3,np.inf)
    return row


def acceptable(row, kind, tolerance):
    l2, phase = tolerance
    return row['ok'] and row[kind][0]<=l2 and row[kind][1]<=phase


def best_step(rows, kind, tolerance):
    # Største testede godkjente dt, ikke et bevist globalt maksimum.
    for n in sorted(rows):
        if acceptable(rows[n],kind,tolerance):
            return rows[n]
    return None


def search(case, method, tolerances=TOLERANCES, coarse_trials=COARSE_TRIALS,
           refinements=REFINEMENTS, max_steps=MAX_STEPS, min_trials=3):
    rows = {}
    n = start_steps(case,method)
    # Grovt søk over tidssteg med faktor 1.8. Stopper når alle krav har
    # minst ett godkjent steg, ellers etter et begrenset antall forsøk.
    for i in range(coarse_trials):
        if n>max_steps:
            break
        rows[n] = evaluate(case,method,n)
        done = True
        for tol in tolerances.values():
            for kind in ['temporal','total']:
                if best_step(rows,kind,tol) is None:
                    done = False
        if done and i+1>=min_trials:
            break
        # Når temporalfeilen er på referansens toleransenivå, er det
        # lite meningsfullt å fortsette mot stadig mindre tidssteg.
        # Ikke et bevis på at utestede steg ikke kan godkjennes.
        row = rows[n]
        if i>=2 and row['ok'] and row['temporal'][0]<=5e-4 and row['temporal'][1]<=0.05:
            break
        n = int(np.ceil(1.8*n))
    # Hvis temporal nøyaktighet fortsatt ikke er oppnådd, fortsetter søket
    # inntil det strengeste temporale kravet er funnet eller stegtaket nås.
    # Dette er særlig relevant for Heun ved lange simuleringer.
    while n<=max_steps and n not in rows:
        missing = False
        for tol in tolerances.values():
            if best_step(rows,'temporal',tol) is None:
                missing = True
        if not missing:
            break
        rows[n] = evaluate(case,method,n)
        n = int(np.ceil(1.8*n))
    # Lokal raffinering mellom største godkjente og nærmeste større
    # ikke-godkjente tidssteg. Samme fremgangsmåte for alle metoder.
    for tol in tolerances.values():
        for kind in ['temporal','total']:
            for i in range(refinements):
                best = best_step(rows,kind,tol)
                if best is None:
                    break
                larger = [n for n in rows if n<best['n']]
                if not larger:
                    break
                n = (max(larger)+best['n'])//2
                if n in rows:
                    break
                rows[n] = evaluate(case,method,n)
    return rows


def compare(case, tolerances=TOLERANCES, coarse_trials=COARSE_TRIALS,
            refinements=REFINEMENTS, max_steps=MAX_STEPS, common=True):
    # Samme felles tidssteg i hver case. Heun vurderes over endelig tid.
    n_common = 4*max(start_steps(case,m) for m in METHODS)
    case['common'] = {}
    case['trials'] = {}
    for method in METHODS:
        rows = search(case,method,tolerances,coarse_trials,refinements,max_steps,
                      min_trials=3 if common else 1)
        if common:
            if n_common not in rows:
                rows[n_common] = evaluate(case,method,n_common)
            case['common'][method] = rows[n_common]
        case['trials'][method] = rows
    return case


def common_table(case):
    result = []
    for method in METHODS:
        row = case['common'][method]
        result.append({'Method':method,'dt (ms)':1000*row['dt'],
                       'Temporal L2 (%)':100*row['temporal'][0],
                       'Temporal |phase| (deg)':row['temporal'][1],
                       'Temporal amplitude (%)':100*row['temporal'][2],
                       'Total L2 (%)':100*row['total'][0],
                       'Total |phase| (deg)':row['total'][1],
                       'Total amplitude (%)':100*row['total'][2], 'Completed':row['ok']})
    return pd.DataFrame(result)


def efficiency(case, tolerances=TOLERANCES, repeats=3):
    # Måler hele simuleringen på nytt. Samme metode og n måles bare én
    # gang hvis tidssteget oppfyller flere krav. Ingen ekstrapolering.
    timings = {}
    result = []
    for label,tol in tolerances.items():
        for kind in ['temporal','total']:
            for method in METHODS:
                rows = case['trials'][method]
                best = best_step(rows,kind,tol)
                info = {'Tolerance':label,'Reference':kind,'Method':method,
                        'Passed':best is not None,'Trials':len(rows),
                        'Smallest tested dt (ms)':1000*min(case['T']/n for n in rows),
                        'dt (ms)':np.nan,'L2 (%)':np.nan,'Phase (deg)':np.nan,
                        'Amplitude (%)':np.nan,'Work':np.nan,'Runtime (s)':np.nan,
                        'Timing range (s)':np.nan,'Runtime min (s)':np.nan,'Runtime max (s)':np.nan}
                if best is not None:
                    key = (method,best['n'])
                    if key not in timings:
                        times = []
                        for i in range(repeats):
                            run = simulate(case['model'],method,case['fp'],case['tp'],case['T'],best['n'])
                            if not run['ok']:
                                raise RuntimeError('Selected simulation failed during timing')
                            times.append(run['seconds'])
                        timings[key] = (np.median(times),max(times)-min(times),min(times),max(times))
                    e = best[kind]
                    info.update({'dt (ms)':1000*best['dt'],'L2 (%)':100*e[0],
                                 'Phase (deg)':e[1],'Amplitude (%)':100*e[2],
                                 'Work':best['work'],'Runtime (s)':timings[key][0],
                                 'Timing range (s)':timings[key][1],
                                 'Runtime min (s)':timings[key][2],'Runtime max (s)':timings[key][3]})
                result.append(info)
    df = pd.DataFrame(result)
    df['Speedup'] = np.nan
    df['Work speedup'] = np.nan
    for label in tolerances:
        for kind in ['temporal','total']:
            mask = (df['Tolerance']==label)&(df['Reference']==kind)
            lf = df[mask & (df['Method']=='Leapfrog')].iloc[0]
            if lf['Passed']:
                df.loc[mask,'Speedup'] = lf['Runtime (s)']/df.loc[mask,'Runtime (s)']
                df.loc[mask,'Work speedup'] = lf['Work']/df.loc[mask,'Work']
    return df


def plot_accuracy(case, title):
    # Samme fullstendige simuleringer brukes til alle feilmål.
    fig, axes = plt.subplots(2,3,figsize=(12,6.5))
    for i,kind in enumerate(['temporal','total']):
        for method in METHODS:
            rows = case['trials'][method]
            good = []
            for n in sorted(rows,reverse=True):
                if rows[n]['ok']:
                    good.append(rows[n])
            if not good:
                continue
            dt = np.array([r['dt'] for r in good])*1000
            e = np.array([r[kind] for r in good])
            for j,scale in enumerate([100,1,100]):
                plot_method(axes[i,j],dt,np.maximum(e[:,j]*scale,1e-12),method,marker='.')
        for j,label in enumerate(['L2 error (%)','Absolute phase shift (deg)','Peak amplitude error (%)']):
            ax = axes[i,j]
            ax.set(xscale='log',yscale='log',xlabel='Time step (ms)',ylabel=label,title=kind.capitalize())
            if j<2:
                ax.axhline(5,color='grey',linestyle=':')
                ax.axhline(1,color='grey',linestyle='--')
            ax.grid(alpha=.25)
    axes[0,0].legend(fontsize=7,ncol=2)
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def plot_work(case,title):
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    for ax,kind in zip(axes,['temporal','total']):
        for method in METHODS:
            rows = case['trials'][method]
            good = [rows[n] for n in sorted(rows) if rows[n]['ok']]
            if good:
                plot_method(ax,[r['work'] for r in good],
                            [max(100*r[kind][0],1e-12) for r in good],method,marker='.')
        ax.axhline(5,color='grey',linestyle=':')
        ax.axhline(1,color='grey',linestyle='--')
        ax.set(xscale='log',yscale='log',xlabel='Spatial derivative evaluations',ylabel='L2 error (%)',title=kind.capitalize())
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=8,ncol=2)
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()
