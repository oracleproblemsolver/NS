"""
NS 압력 적분상수 설계 — 단일 파일판 (문서: NS_ATG_맥락, NS_수치선형대수_관점)

  python ns_design.py            전체 실행 (약 1분 40초)
  python ns_design.py --quick    7절 임계 Re 탐색·8절 제외 (약 15초)
  python ns_design.py 7 9        특정 절만 (1 = 1~5절, 7, 8, 9, 10)

절 구성
  sec1_5     1~5절: 1D 채널, 적분상수 K/Q
  sec7       7절: Orr–Sommerfeld + 압력 이어붙이기
  sec8       8절: K 고정 vs Q 고정 quasi-linear
  sec9       9절: 3D OS–Squire + 연분수
  sec10_atg  10절: ATG 대응 3D NS
  sec10_nla  10절: 수치선형대수 검증
"""
import sys
import math
import time
from fractions import Fraction
from itertools import product

import numpy as np
import scipy.linalg as sla
from numpy.polynomial import chebyshev as C



##############################################################################
# 1~5절: 1D 채널, 적분상수 K/Q
##############################################################################
# 채널 흐름에서 '압력 적분상수' K(t)를 물리 입력으로 다루는 수치 실험.
#
# 모델 (ρ=1, x-주기, 벽 y=±h 점착):
#     u = (U(y,t), 0, 0),  p = -K(t) x + (주기 성분 = 0)
#     ∂t U = K(t) + ν ∂yy U,   U(±h,t) = 0
#
# 세 가지 실험:
#   1) K 상수        -> 포아죄유 해와 비교
#   2) K(t) 맥동      -> Womersley(채널판) 해석해와 비교
#   3) 유량 Q 고정    -> K(t)를 라그랑주 승수로 역산 (적분상수를 유량조건이 고정)
#   + 에너지 수지: K·Q = ν ∫ U_y² dy (정상상태)

def sec1_5():

    h, nu = 1.0, 0.1
    N = 201
    y = np.linspace(-h, h, N)
    dy = y[1] - y[0]
    yi = y[1:-1]
    n = N - 2

    # 내부점 라플라시안 (Dirichlet 0)
    L = (np.diag(-2*np.ones(n)) + np.diag(np.ones(n-1), 1) + np.diag(np.ones(n-1), -1)) / dy**2
    I = np.eye(n)
    w = np.full(n, dy)  # 사다리꼴 적분 가중치 (경계값 0이라 내부점만)


    def flux(U):
        return w @ U


    def run(Kfun, T, dt, U0=None, Qfix=None):
        """Crank-Nicolson. Qfix가 주어지면 K(t)를 매 스텝 유량조건으로 결정."""
        A = I - 0.5*dt*nu*L
        B = I + 0.5*dt*nu*L
        Ainv = np.linalg.inv(A)
        U = np.zeros(n) if U0 is None else U0.copy()
        one = np.ones(n)
        g = Ainv @ one * dt          # K 단위 입력에 대한 응답
        t = 0.0
        Ks = []
        steps = int(round(T/dt))
        for _ in range(steps):
            base = Ainv @ (B @ U)
            if Qfix is None:
                K = Kfun(t + 0.5*dt)
            else:
                K = (Qfix - flux(base)) / flux(g)   # 다음 스텝 유량 = Qfix 되도록
            U = base + K*g
            t += dt
            Ks.append(K)
        return U, np.array(Ks), t


    def report(name, err):
        print(f"{name}: max err = {err:.3e}")

    # 1) 정상 포아죄유
    K0 = 1.0
    U, _, _ = run(lambda t: K0, T=60.0, dt=0.01)
    Uex = K0/(2*nu)*(h**2 - yi**2)
    report("1) Poiseuille (K const)", np.max(np.abs(U - Uex)))
    Q_num, Q_ex = flux(U), 2*K0*h**3/(3*nu)
    print(f"   Q num={Q_num:.6f}  exact={Q_ex:.6f}")
    Uy = np.gradient(np.concatenate([[0], U, [0]]), dy)
    diss = nu*np.trapezoid(Uy**2, dx=dy)
    print(f"   energy: K*Q={K0*Q_num:.6f}  nu*int(Uy^2)={diss:.6f}")

    # 2) 맥동 K(t) = K1 cos(wt)  -> 진동 성분만 비교 (정상분은 1)에서 확인)
    K1, om = 1.0, 2.0
    lam = np.sqrt(1j*om/nu)
    def U_wom(yv, t):
        return np.real(K1/(1j*om) * (1 - np.cosh(lam*yv)/np.cosh(lam*h)) * np.exp(1j*om*t))
    T2 = 60.0
    U2, _, t2 = run(lambda t: K1*np.cos(om*t), T=T2, dt=0.002,
                    U0=U_wom(yi, 0.0))
    report("2) Womersley (K(t) pulsatile)", np.max(np.abs(U2 - U_wom(yi, t2))))

    # 같은 초기값, 다른 K(t) -> 다른 해 (적분상수가 해를 바꿈)
    Ua, _, _ = run(lambda t: 1.0, T=5.0, dt=0.01)
    Ub, _, _ = run(lambda t: 2.0, T=5.0, dt=0.01)
    print(f"   same U0=0, K=1 vs K=2 at t=5: max|Ua-Ub| = {np.max(np.abs(Ua-Ub)):.4f}")

    # 3) 유량 고정 -> K(t) 역산, 정상 K = 3νQ/(2h³)
    Q0 = 1.0
    U3, Ks, _ = run(None, T=60.0, dt=0.01, Qfix=Q0)
    K_ex = 3*nu*Q0/(2*h**3)
    print(f"3) Fixed flux Q={Q0}: K_final={Ks[-1]:.6f}  exact={K_ex:.6f}  "
          f"flux={flux(U3):.6f}")
    report("   profile vs Poiseuille", np.max(np.abs(U3 - K_ex/(2*nu)*(h**2-yi**2))))



##############################################################################
# 7절: Orr–Sommerfeld + 압력 이어붙이기
##############################################################################
# 변수분리 → 연립방정식 (Orr–Sommerfeld) + 압력의 '적분형'과 '분수형' 이어붙이기.
#
# 기저류 U(y)=1-y² (K = 2/Re 로 구동되는 포아죄유), Re = 1/ν, y∈[-1,1].
# 섭동 (u,v,p) = (û,v̂,p̂)(y) · exp(iαx + σt)   ← 변수분리
#
#   x-운동량: (σ+iαU)û + U'v̂ = -iα p̂ + ν(D²-α²)û
#   y-운동량: (σ+iαU)v̂       = -D p̂  + ν(D²-α²)v̂
#   연속:     iα û + D v̂ = 0                → û = i Dv̂ / α            (분수형 1)
#
#   분수형 압력 (x식에서):  p̂_F = [ν(D²-α²)û - (σ+iαU)û - U'v̂] / (iα)
#   적분형 압력 (y식에서):  p̂_I(y) = p̂(-1) - ∫_{-1}^{y} [(σ+iαU)v̂ - ν(D²-α²)v̂] dy'
#
#   두 식을 이어붙이는 조건  D p̂_F = D p̂_I  이 곧 Orr–Sommerfeld 방정식:
#     (σ+iαU)(D²-α²)v̂ - iαU''v̂ = ν(D²-α²)²v̂,   v̂ = Dv̂ = 0 (벽)
#   체비쇼프 콜로케이션으로 이산화 → 일반화 고유값 연립방정식 A v = σ B v.



def cheb(N):
    x = np.cos(np.pi*np.arange(N+1)/N)
    c = np.hstack([2, np.ones(N-1), 2]) * (-1)**np.arange(N+1)
    X = np.tile(x, (N+1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1/c) / (dX + np.eye(N+1))
    D -= np.diag(D.sum(axis=1))
    return D, x


def os_matrices(N, alpha, Re):
    D, x = cheb(N)
    D2 = D @ D
    D3 = D2 @ D
    D4 = D3 @ D
    y = x[1:-1]
    S = np.diag(1/(1-y**2))
    # 클램프 BC: v = (1-y²) f  (Trefethen, Spectral Methods in MATLAB, p.40)
    D4c = (np.diag(1-y**2) @ D4[1:-1, 1:-1] - 8*np.diag(y) @ D3[1:-1, 1:-1]
           - 12*D2[1:-1, 1:-1]) @ S
    D2i = D2[1:-1, 1:-1]
    I = np.eye(N-1)
    U = 1 - y**2
    Upp = -2*np.ones_like(y)
    a2 = alpha**2
    L2 = D2i - a2*I
    L4 = D4c - 2*a2*D2i + a2**2*I
    # σ B v = A v
    B = L2
    A = L4/Re - 1j*alpha*np.diag(U) @ L2 + 1j*alpha*np.diag(Upp)
    return A, B, D, x


def least_stable(N, alpha, Re):
    A, B, D, x = os_matrices(N, alpha, Re)
    sig, V = sla.eig(A, B)
    ok = np.isfinite(sig)
    sig, V = sig[ok], V[:, ok]
    k = np.argmax(sig.real)
    return sig[k], V[:, k], sig, D, x


def pressure_glue_check(N, alpha, Re, M=200):
    """고유벡터로 분수형 p̂_F 와 적분형 p̂_I 를 각각 계산해 비교.
    v=(1-y²)f, f(±1)=0 (이산화와 동일). f를 체비쇼프 계수로 보간해 세밀격자(M)로 옮기면
    v 는 차수 N+2 ≤ M 다항식이라 세밀격자 미분이 정확하다."""
    from numpy.polynomial import chebyshev as C
    s, vin, _, D, x = least_stable(N, alpha, Re)
    nu = 1/Re
    f = np.concatenate([[0], vin/(1-x[1:-1]**2), [0]])
    cf = C.chebfit(x, f.real, N) + 1j*C.chebfit(x, f.imag, N)
    Df, X = cheb(M)
    fX = C.chebval(X, cf.real) + 1j*C.chebval(X, cf.imag)
    v = (1 - X**2)*fX
    Dv = Df @ v
    D2v = Df @ Dv
    U = 1 - X**2
    Up = -2*X
    a2 = alpha**2
    uh = 1j*Dv/alpha                                   # 분수형 1 (연속)
    D2u = Df @ (Df @ uh)
    pF = (nu*(D2u - a2*uh) - (s + 1j*alpha*U)*uh - Up*v) / (1j*alpha)   # 분수형 압력
    rhs = (s + 1j*alpha*U)*v - nu*(D2v - a2*v)
    # 적분형: q(y) = pF(-1) - ∫_{-1}^{y} rhs   (체비쇼프 부정적분, 정확)
    cr = C.chebfit(X, rhs.real, M) + 1j*C.chebfit(X, rhs.imag, M)
    ci = C.chebint(cr.real, lbnd=-1) + 1j*C.chebint(cr.imag, lbnd=-1)
    pI = pF[-1] - (C.chebval(X, ci.real) + 1j*C.chebval(X, ci.imag))
    return s, np.max(np.abs(pF - pI))/np.max(np.abs(pF))


def sec7():
    # 벤치마크: Orszag (1971), α=1, Re=10000 :  c = 0.23752649 + 0.00373967 i
    alpha, Re = 1.0, 10000.0
    for N in (60, 100, 140):
        s, *_ = least_stable(N, alpha, Re)
        c = 1j*s/alpha
        print(f"N={N:3d}  sigma={s.real:+.8f}{s.imag:+.8f}i   c={c.real:.8f}{c.imag:+.8f}i")
    print("Orszag 1971 ref         c=0.23752649+0.00373967i")

    # 임계 Re 탐색 (α 스캔 + 이분법)  ref: Re_c ≈ 5772.22, α_c ≈ 1.02056
    def maxgrowth(Re):
        al = np.linspace(0.95, 1.10, 31)
        g = [least_stable(80, a, Re)[0].real for a in al]
        i = int(np.argmax(g))
        # 국소 정밀화
        a_lo, a_hi = al[max(i-1, 0)], al[min(i+1, len(al)-1)]
        for _ in range(25):
            m1 = a_lo + (a_hi-a_lo)/3; m2 = a_hi - (a_hi-a_lo)/3
            if least_stable(80, m1, Re)[0].real < least_stable(80, m2, Re)[0].real:
                a_lo = m1
            else:
                a_hi = m2
        a = 0.5*(a_lo+a_hi)
        return least_stable(80, a, Re)[0].real, a
    lo, hi = 5000.0, 6500.0
    for _ in range(30):
        mid = 0.5*(lo+hi)
        if maxgrowth(mid)[0] > 0:
            hi = mid
        else:
            lo = mid
    g, ac = maxgrowth(hi)
    print(f"critical: Re_c={hi:.2f}  alpha_c={ac:.5f}   (ref 5772.22, 1.02056)")

    # 압력 이어붙이기 검증
    for (a, R) in [(1.0, 10000.0), (1.02056, 5772.22), (0.5, 2000.0)]:
        s, err = pressure_glue_check(80, a, R)
        print(f"glue check α={a}, Re={R:.0f}: rel |p_F - p_I| = {err:.2e}")



##############################################################################
# 8절: K 고정 vs Q 고정 quasi-linear
##############################################################################
# 변수분리 연립계 (평균류 + 단일 파동모드, quasi-linear) 로
# '적분상수 K(t) 고정' vs '유량 Q 고정' 비교.
#
#   u = U0(y,t) + [û(y,t) e^{iαx} + c.c.],  v = v̂ e^{iαx} + c.c.
#   평균 모드 (k=0):  ∂t U0 = K(t) + ν D²U0 - D R,   R = ⟨u'v'⟩ = 2 Re(û v̂*)
#   파동 모드 (k=α):  ∂t (D²-α²) v̂ = [ -iα U0 (D²-α²) + iα U0'' + ν (D²-α²)² ] v̂
#   분수형 연결:      û = i Dv̂ / α
#   압력: 평균모드 = -K(t)x (적분상수),  파동모드 = os_separation.py 의 분수형/적분형.
#
#   모드 A: K(t) = K0 = 2/Re 고정 (압력 구동)
#   모드 B: Q = ∫U0 dy = 4/3 고정 (유량 구동, K(t)는 라그랑주 승수)
# 시간적분: 전부 Crank–Nicolson (U0는 매 스텝 갱신).



def clenshaw_curtis_weights(N):
    theta = np.pi*np.arange(N+1)/N
    w = np.zeros(N+1)
    v = np.ones(N-1)
    if N % 2 == 0:
        w[0] = w[N] = 1/(N**2-1)
        for k in range(1, N//2):
            v -= 2*np.cos(2*k*theta[1:-1])/(4*k*k-1)
        v -= np.cos(N*theta[1:-1])/(N**2-1)
    else:
        w[0] = w[N] = 1/N**2
        for k in range(1, (N-1)//2+1):
            v -= 2*np.cos(2*k*theta[1:-1])/(4*k*k-1)
    w[1:-1] = 2*v/N
    return w


def simulate(mode, Re=10000.0, alpha=1.0, N=64, dt=0.05, T=6000.0, A0=1e-4, every=200):
    nu = 1/Re
    D, x = cheb(N)
    D2, D3, D4 = D@D, D@D@D, D@D@D@D
    y = x[1:-1]
    n = N-1
    I = np.eye(n)
    w = 1 - y**2
    S = np.diag(1/w)
    D4c = (np.diag(w)@D4[1:-1, 1:-1] - 8*np.diag(y)@D3[1:-1, 1:-1] - 12*D2[1:-1, 1:-1])@S
    D2i = D2[1:-1, 1:-1]
    a2 = alpha**2
    L2 = D2i - a2*I
    L4 = D4c - 2*a2*D2i + a2**2*I
    cw = clenshaw_curtis_weights(N)[1:-1]

    # 평균류: 내부점 CN
    Am = I - 0.5*dt*nu*D2i
    Bm = I + 0.5*dt*nu*D2i
    lum = sla.lu_factor(Am)
    g = sla.lu_solve(lum, dt*np.ones(n))

    U0 = 1 - y**2
    K0 = 2/Re
    Q0 = cw @ U0
    # 초기 파동 = 기저류의 최불안정 OS 고유모드
    s, vin, *_ = least_stable(N, alpha, Re)
    v = vin / np.max(np.abs(vin)) * A0

    def dv_full(vint):
        """v=(1-y²)f, f(±1)=0 → 곱의 법칙으로 정확한 Dv (전체 격자)"""
        f = np.concatenate([[0], vint/w, [0]])
        Df = D @ f
        return (1 - x**2)*Df - 2*x*f

    hist = []
    steps = int(round(T/dt))
    K = K0
    for it in range(steps+1):
        if it % every == 0:
            amp = np.sqrt(cw @ (np.abs(v)**2 + np.abs(1j*dv_full(v)[1:-1]/alpha)**2))
            hist.append((it*dt, amp, cw @ U0, K))
        if it == steps:
            break
        # 파동모드 CN (U0 현재값)
        U0pp = D2i @ U0 + (D2[1:-1, 0]*0 + D2[1:-1, -1]*0)
        Lop = -1j*alpha*np.diag(U0)@L2 + 1j*alpha*np.diag(U0pp) + nu*L4
        v = np.linalg.solve(L2 - 0.5*dt*Lop, (L2 + 0.5*dt*Lop)@v)
        # 레이놀즈 응력
        vf = np.concatenate([[0], v, [0]])
        uf = 1j*dv_full(v)/alpha
        R = 2*np.real(uf*np.conj(vf))
        dR = (D @ R)[1:-1]
        base = sla.lu_solve(lum, Bm@U0 - dt*dR)
        if mode == "K":
            K = K0
        else:
            K = (Q0 - cw@base)/(cw@g)
        U0 = base + K*g
    return np.array(hist), U0, y


def sec8():
    out = {}
    for mode in ("K", "Q"):
        t0 = time.time()
        h, U0, y = simulate(mode)
        out[mode] = (h, U0)
        print(f"[{mode}-fixed] {time.time()-t0:.1f}s")
        for row in h[::len(h)//10]:
            print(f"   t={row[0]:7.1f}  amp={row[1]:.4e}  Q={row[2]:.6f}  K*Re/2={row[3]*1e4/2:.6f}")
        print(f"   final: amp={h[-1,1]:.4e}  Q={h[-1,2]:.6f}  K*Re/2={h[-1,3]*1e4/2:.6f}")
    np.savez("ql_results.npz", hK=out["K"][0], hQ=out["Q"][0], UK=out["K"][1], UQ=out["Q"][1], y=y)



##############################################################################
# 9절: 3D OS–Squire + 연분수
##############################################################################
# 3차원 채널 NS — 사용자 설계안
#   압력: 적분형(적분상수) + 분수형(1/k²)  이어붙이기
#   나머지: 변수분리 e^{i(αx+βz)+σt} → 연립방정식 (Orr–Sommerfeld + Squire)
#   y방향 압력 헬름홀츠 풀이: 3점 차분 → 토마스 소거 = 연분수
#
# 기저류 U = 1 - y² (평균 압력 기울기 K = 2/Re 가 적분상수), y∈[-1,1], Re = 1/ν
# k² = α² + β²
#
#   x: (σ+iαU)û + U'v̂ = -iα p̂ + ν(D²-k²)û
#   y: (σ+iαU)v̂       = -D p̂  + ν(D²-k²)v̂
#   z: (σ+iαU)ŵ       = -iβ p̂ + ν(D²-k²)ŵ
#   연속: iαû + Dv̂ + iβŵ = 0
#
#   분수형 압력 (x식·α + z식·β 조합 ÷ k²):
#      p̂_F = [ -(σ+iαU)Dv̂ + iαU'v̂ + νD(D²-k²)v̂ ] / k²
#   적분형 압력 (y식 적분):
#      p̂_I(y) = p̂(-1) - ∫_{-1}^{y} [(σ+iαU)v̂ - ν(D²-k²)v̂] dy'
#   이어붙이기 D p̂_F = D p̂_I  →  3D Orr–Sommerfeld
#      (σ+iαU)(D²-k²)v̂ - iαU''v̂ = ν(D²-k²)²v̂
#   수직 와도 η̂ = iβû - iαŵ  →  Squire
#      (σ+iαU)η̂ - ν(D²-k²)η̂ = -iβU'v̂
#   연립: [B 0;0 I] (v,η) σ = [A_os 0; C A_sq] (v,η)



def ops(N):
    D, x = cheb(N)
    D2, D3, D4 = D@D, D@D@D, D@D@D@D
    y = x[1:-1]
    w = 1 - y**2
    D4c = (np.diag(w)@D4[1:-1, 1:-1] - 8*np.diag(y)@D3[1:-1, 1:-1]
           - 12*D2[1:-1, 1:-1])@np.diag(1/w)
    return D, x, y, D2[1:-1, 1:-1], D4c


def os_squire(N, alpha, beta, Re):
    D, x, y, D2i, D4c = ops(N)
    n = N-1
    I = np.eye(n)
    k2 = alpha**2 + beta**2
    U, Up, Upp = 1-y**2, -2*y, -2*np.ones_like(y)
    nu = 1/Re
    L2 = D2i - k2*I
    L4 = D4c - 2*k2*D2i + k2**2*I
    Aos = nu*L4 - 1j*alpha*np.diag(U)@L2 + 1j*alpha*np.diag(Upp)
    Asq = nu*L2 - 1j*alpha*np.diag(U)
    Cvz = -1j*beta*np.diag(Up)
    A = np.block([[Aos, np.zeros((n, n))], [Cvz, Asq]])
    B = np.block([[L2, np.zeros((n, n))], [np.zeros((n, n)), I]])
    sig, V = sla.eig(A, B)
    ok = np.isfinite(sig)
    sig, V = sig[ok], V[:, ok]
    k = np.argmax(sig.real)
    return sig[k], V[:n, k], V[n:, k], sig, x, y


def pressure_glue_3d(N, alpha, beta, Re, M=200):
    # OS 모드(v≠0)만 대상: Squire 모드는 v=0 이라 압력 비교가 무의미
    s, vin, _, sig, x, y = os_squire(N, alpha, beta, Re)
    n = N-1
    D, xx, yy, D2i, D4c = ops(N)
    I = np.eye(n); k2_ = alpha**2+beta**2
    U_, Upp_ = 1-yy**2, -2*np.ones_like(yy)
    L2 = D2i-k2_*I; L4 = D4c-2*k2_*D2i+k2_**2*I
    Aos = L4/Re - 1j*alpha*np.diag(U_)@L2 + 1j*alpha*np.diag(Upp_)
    so, Vo = sla.eig(Aos, L2)
    okk = np.isfinite(so); so, Vo = so[okk], Vo[:, okk]
    j = np.argmax(so.real); s, vin = so[j], Vo[:, j]
    nu = 1/Re
    k2 = alpha**2 + beta**2
    f = np.concatenate([[0], vin/(1-y**2), [0]])
    cf = C.chebfit(x, f.real, N) + 1j*C.chebfit(x, f.imag, N)
    Df, X = cheb(M)
    v = (1-X**2)*(C.chebval(X, cf.real) + 1j*C.chebval(X, cf.imag))
    Dv = Df@v
    D2v = Df@Dv
    D3v = Df@D2v
    U, Up = 1-X**2, -2*X
    pF = (-(s+1j*alpha*U)*Dv + 1j*alpha*Up*v + nu*(D3v - k2*Dv)) / k2     # 분수형
    rhs = (s+1j*alpha*U)*v - nu*(D2v - k2*v)
    cr = C.chebfit(X, rhs.real, M) + 1j*C.chebfit(X, rhs.imag, M)
    ci = C.chebint(cr.real, lbnd=-1) + 1j*C.chebint(cr.imag, lbnd=-1)
    pI = pF[-1] - (C.chebval(X, ci.real) + 1j*C.chebval(X, ci.imag))     # 적분형
    return s, np.max(np.abs(pF-pI))/np.max(np.abs(pF))


# ---------- 연분수 ----------
def helmholtz_continued_fraction(k, f, pL, pR, h):
    """(D²-k²)p = f, 3점 차분 → 삼중대각. 토마스 소거의 피벗이 연분수:
         d_1 = -(2+h²k²),   d_j = -(2+h²k²) - 1/d_{j-1}
       = -(2+h²k²) - 1/(-(2+h²k²) - 1/(-(2+h²k²) - ...))
    """
    n = len(f)
    a = -(2 + (h*k)**2)
    r = h*h*f.astype(complex)
    r[0] -= pL
    r[-1] -= pR
    d = np.empty(n, complex)
    g = np.empty(n, complex)
    d[0], g[0] = a, r[0]
    for j in range(1, n):
        d[j] = a - 1/d[j-1]            # 연분수 한 층
        g[j] = r[j] - g[j-1]/d[j-1]
    p = np.empty(n, complex)
    p[-1] = g[-1]/d[-1]
    for j in range(n-2, -1, -1):
        p[j] = (g[j] - p[j+1])/d[j]
    return p, d


def dtn_continued_fraction(k, n):
    """경계값(적분상수) p(1)=1, p(-1)=0 일 때 벽 법선기울기 p'(1)/p(1).
       연분수 비율 r_j = p_j/p_{j-1} = (2+h²k²) - 1/r_{j-1},  r_1 = ∞(p_0=0)
       정확값: k·coth(2k)"""
    h = 2/(n+1)
    r = np.inf
    rs = []
    for _ in range(n+1):
        r = (2 + (h*k)**2) - (0 if np.isinf(r) else 1/r)
        rs.append(r)
    # rs[-1] = p(1)/p(1-h), rs[-2] = p(1-h)/p(1-2h);  2차 한쪽 차분
    p1, pm1 = 1.0, 1/rs[-1]
    pm2 = pm1/rs[-2]
    return (3*p1 - 4*pm1 + pm2)/(2*h), k/np.tanh(2*k)


def sec9():
    Re, a, b = 10000.0, 1.0, 0.5
    k = np.hypot(a, b)
    s3, *_ = os_squire(100, a, b, Re)
    # 스콰이어 변환: 2D (α̃=k, Re2=Re·α/k) 의 고유값 σ2 →  σ3 = σ2·α/k
    s2, *_ = os_squire(100, k, 0.0, Re*a/k)
    print(f"3D (α={a},β={b},Re={Re:.0f}) σ = {s3:.8f}")
    print(f"Squire 변환 예측           σ = {s2*a/k:.8f}")
    s2d, *_ = os_squire(100, 1.0, 0.0, Re)
    print(f"2D 확인 (β=0) c = {1j*s2d:.8f}   (Orszag 0.23752649+0.00373967j)")

    for (aa, bb, R) in [(1.0, 0.5, 1e4), (1.0, 1.0, 5000.0), (0.5, 2.0, 2000.0)]:
        s, e = pressure_glue_3d(80, aa, bb, R)
        print(f"glue 3D α={aa},β={bb},Re={R:.0f}: rel|p_F-p_I| = {e:.2e}")

    # 연분수 압력 풀이 검증: (D²-k²)p = f,  정확해 p = sin(πy)+y  (f 맞춰 생성)
    for n in (50, 100, 200, 400):
        yy = np.linspace(-1, 1, n+2)
        h = yy[1]-yy[0]
        pe = np.sin(np.pi*yy) + yy
        ff = -np.pi**2*np.sin(np.pi*yy) - k**2*pe
        p, d = helmholtz_continued_fraction(k, ff[1:-1], pe[0], pe[-1], h)
        print(f"CF Helmholtz n={n:4d}: max err={np.max(np.abs(p-pe[1:-1])):.3e}  "
              f"pivot→{d[-1].real:.6f}")
    for n in (50, 200, 800):
        num, ex = dtn_continued_fraction(k, n)
        print(f"CF DtN n={n:4d}: p'/p={num:.6f}  exact k·coth(2k)={ex:.6f}")



##############################################################################
# 10절: ATG 대응 3D NS
##############################################################################
# ATG(산술 텐서 기하학) 맥락의 3D NS 설계 — 주기 영역 T³ (Clay 설정 B)
#
# 대응표
#   ATG 지표점(인덱스)        ↔ 푸리에 파수 k ∈ Z³ (격자점, 산술 대상)
#   3점 공유 텐서            ↔ 비선형항 삼중항 T(k|p,q), p+q=k  (닫힌 삼각형)
#   공유 비용 = 반둘레        ↔ s = (|p|+|q|+|k|)/2,  독립 전달 = 둘레 2s
#   높이 H(k)                ↔ |k|² (사영 분수의 분모)
#   실수 오차 + 합동 조건      ↔ 스펙트럼 근-축퇴 |Δ| (디오판토스) + x²-y² ≢ 2 (mod 4)
#   적분상수                  ↔ k=0 모드 (평균 운동량, 보존)
#   적분 부등식               ↔ 에너지 부등식 dE/dt = -2νΩ ≤ 0
#   분수꼴 압력               ↔ P(k) = I - k kᵀ/|k|²
#   변수분리 연립             ↔ 갈레르킨 연립 ODE (u_k(t))
#   연분수                    ↔ 종횡비 θ² 의 연분수 수렴분수 → 근-공명 파수쌍
#
# 실험
#   A. 사영 P(k): 정확 유리수 연산으로 P²=P, Pk=0 (분모 = 높이 |k|²)
#   B. 삼중항 비용: |k|≤R 격자에서 활성 삼중항의 반둘레 분포
#   C. 디오판토스/연분수: 종횡비 θ²=√2 토러스에서 근-축퇴 파수쌍 = 연분수 수렴분수 (+합동 필터)
#   D. 3D 의사스펙트럼 NS (Taylor–Green, 32³): 발산 0, k=0 보존, 에너지 수지 검증



# ---------- A ----------
def projector_exact(k):
    k = [Fraction(x) for x in k]
    H = sum(x*x for x in k)
    P = [[(1 if i == j else 0) - k[i]*k[j]/H for j in range(3)] for i in range(3)]
    return P, H


def check_A():
    rng = np.random.default_rng(0)
    bad = 0
    for _ in range(500):
        k = tuple(int(x) for x in rng.integers(-9, 10, 3))
        if k == (0, 0, 0):
            continue
        P, H = projector_exact(k)
        P2 = [[sum(P[i][m]*P[m][j] for m in range(3)) for j in range(3)] for i in range(3)]
        Pk = [sum(P[i][m]*k[m] for m in range(3)) for i in range(3)]
        dens = {x.denominator for row in P for x in row}
        if P2 != P or any(Pk) or any(H % d for d in dens):
            bad += 1
    return bad


# ---------- B ----------
def check_B(R=4):
    pts = [k for k in product(range(-R, R+1), repeat=3) if 0 < sum(x*x for x in k) <= R*R]
    S = set(pts)
    ratios = []
    count = 0
    for k in pts:
        for p in pts:
            q = (k[0]-p[0], k[1]-p[1], k[2]-p[2])
            if q not in S:
                continue
            nk, np_, nq = (math.sqrt(sum(x*x for x in v)) for v in (k, p, q))
            s = 0.5*(nk+np_+nq)
            ratios.append(s/max(nk, np_, nq))   # 반둘레 / 최장변 ∈ [1, 1.5]
            count += 1
    r = np.array(ratios)
    return count, r.min(), r.max(), np.mean(r), np.mean(np.isclose(r, 1.5, atol=1e-12))


# ---------- C ----------
def cf_sqrt2(n):
    a = [1] + [2]*(n-1)
    h0, h1, k0, k1 = 1, a[0], 0, 1
    out = [(h1, k1)]
    for ai in a[1:]:
        h0, h1 = h1, ai*h1 + h0
        k0, k1 = k1, ai*k1 + k0
        out.append((h1, k1))
    return out


def diff_of_squares(n):
    n = abs(n)
    for d in range(1, int(math.isqrt(n))+1):
        if n % d == 0:
            e = n//d
            if (d+e) % 2 == 0:
                return ((e+d)//2, (e-d)//2)
    return None


def check_C(nconv=8, Kmax=60):
    th2 = math.sqrt(2.0)
    rows = []
    for (p, q) in cf_sqrt2(nconv):
        gap = abs(p - q*th2)
        okp, okq = p % 4 != 2, q % 4 != 2
        rows.append((p, q, gap, okp, okq, diff_of_squares(p), diff_of_squares(q)))
    # 브루트포스: |a1²-a2² - θ²(b2²-b1²)| 최소 (높이 ≤ Kmax)
    sq = np.arange(Kmax+1)**2
    A = np.unique((sq[:, None]-sq[None, :]).ravel())
    A = A[A > 0]
    best = {}
    for n in A:
        if n > Kmax**2 // 4:
            continue
        m = round(n*th2)
        for mm in (m-1, m, m+1):
            if mm > 0 and mm % 4 != 2:
                g = abs(mm - n*th2)
                if n not in best or g < best[n][1]:
                    best[n] = (mm, g)
    # 각 상한별 최소 갭 기록
    record = []
    cur = 1e9
    for n in sorted(best):
        mm, g = best[n]
        if g < cur - 1e-15:
            cur = g
            record.append((mm, n, g))
    return rows, record


# ---------- D ----------
def ns3d_taylor_green(N=32, nu=1/100, T=2.0, dt=0.005):
    k1 = np.fft.fftfreq(N, 1/N)
    kz1 = np.fft.rfftfreq(N, 1/N)
    KX, KY, KZ = np.meshgrid(k1, k1, kz1, indexing="ij")
    K2 = KX**2 + KY**2 + KZ**2
    K2s = np.where(K2 == 0, 1, K2)
    dealias = (np.abs(KX) < N/3) & (np.abs(KY) < N/3) & (KZ < N/3)
    x = 2*np.pi*np.arange(N)/N
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    u = np.sin(X)*np.cos(Y)*np.cos(Z)
    v = -np.cos(X)*np.sin(Y)*np.cos(Z)
    w = np.zeros_like(u)
    uh = np.array([np.fft.rfftn(f) for f in (u, v, w)])
    Kv = np.array([KX, KY, KZ])

    def proj(fh):  # 분수꼴 압력: P(k) = I - kkᵀ/|k|²
        kd = (Kv*fh).sum(0)/K2s
        return fh - Kv*kd

    def rhs(uh):
        uu = np.array([np.fft.irfftn(f, s=(N, N, N), axes=(0, 1, 2)) for f in uh])
        wh = 1j*np.array([KY*uh[2]-KZ*uh[1], KZ*uh[0]-KX*uh[2], KX*uh[1]-KY*uh[0]])
        ww = np.array([np.fft.irfftn(f, s=(N, N, N), axes=(0, 1, 2)) for f in wh])
        cr = np.array([uu[1]*ww[2]-uu[2]*ww[1], uu[2]*ww[0]-uu[0]*ww[2], uu[0]*ww[1]-uu[1]*ww[0]])
        nl = np.array([np.fft.rfftn(f) for f in cr])*dealias
        return proj(nl) - nu*K2*uh

    def energy(uh):
        uu = np.array([np.fft.irfftn(f, s=(N, N, N), axes=(0, 1, 2)) for f in uh])
        return 0.5*np.mean((uu**2).sum(0))

    def enstrophy(uh):
        wh = 1j*np.array([KY*uh[2]-KZ*uh[1], KZ*uh[0]-KX*uh[2], KX*uh[1]-KY*uh[0]])
        ww = np.array([np.fft.irfftn(f, s=(N, N, N), axes=(0, 1, 2)) for f in wh])
        return 0.5*np.mean((ww**2).sum(0))

    uh = proj(uh)
    k0 = uh[:, 0, 0, 0].copy()
    ts, Es, Os = [0.0], [energy(uh)], [enstrophy(uh)]
    steps = int(round(T/dt))
    for it in range(steps):
        a = rhs(uh)
        b = rhs(uh + 0.5*dt*a)
        c = rhs(uh + 0.5*dt*b)
        d = rhs(uh + dt*c)
        uh = uh + dt/6*(a + 2*b + 2*c + d)
        ts.append((it+1)*dt); Es.append(energy(uh)); Os.append(enstrophy(uh))
    div = np.max(np.abs(np.array([np.fft.irfftn(f, s=(N, N, N), axes=(0, 1, 2)) for f in [(Kv*uh).sum(0)*1j]])))
    ts, Es, Os = map(np.array, (ts, Es, Os))
    dEdt = np.gradient(Es, ts, edge_order=2)
    budget = np.max(np.abs(dEdt[2:-2] + 2*nu*Os[2:-2]))/np.max(2*nu*Os)
    return dict(div=div, k0drift=np.max(np.abs(uh[:, 0, 0, 0]-k0)), E0=Es[0], ET=Es[-1],
                Omax=Os.max(), tOmax=ts[np.argmax(Os)], budget=budget,
                monotone=bool(np.all(np.diff(Es) <= 1e-15)))


def sec10_atg():
    print("A) 정확 유리수 사영 P(k), 500개 격자 k: 실패 =", check_A())
    c, rmin, rmax, rmean, frac_eq = check_B(4)
    print(f"B) |k|≤4 활성 삼중항 {c}개: 반둘레/최장변 ∈ [{rmin:.4f},{rmax:.4f}], 평균 {rmean:.4f},"
          f" 정삼각형(=1.5) 비율 {frac_eq:.4f}")
    rows, record = check_C()
    print("C) θ²=√2 연분수 수렴분수 p/q, 갭 |p-q√2|, 합동(≢2 mod4) 통과, x²-y² 표현")
    for p, q, g, okp, okq, dp, dq in rows:
        print(f"   {p:5d}/{q:<5d} gap={g:.3e}  p:{okp} q:{okq}  p={dp}  q={dq}")
    print("   브루트포스 기록 갱신 (m, n, |m-n√2|), m,n 모두 x²-y² 꼴:")
    for m, n, g in record:
        print(f"   m={m:5d} n={n:5d} gap={g:.3e}")
    t0 = time.time()
    r = ns3d_taylor_green()
    print(f"D) 3D NS Taylor–Green 32³, ν=1/100, T=2 ({time.time()-t0:.1f}s)")
    for k, v in r.items():
        print(f"   {k} = {v}")



##############################################################################
# 10절: 수치선형대수 검증
##############################################################################
# 10절(수치선형대수판) 검증 스크립트.
#
#   1. 사영 P(k): 부동소수 vs 정확 유리수 — 직교사영의 반올림 오차
#   2. 삼중항 합(직접) vs FFT 인수분해 — 같은 결과, 연산량 비교 (공유 vs 독립 전달)
#   3. 비선형 연산자의 반대칭성: <u, P N(u)> = 0 (이산 에너지 보존)
#   4. 고유값 간격(연분수) → 고유벡터 민감도 ~ ε/gap (Davis–Kahan)
#   5. 헬름홀츠 삼중대각: 대각우세, 피벗 하한, 조건수
#   6. OS 일반화 고유값의 조건수 (비정규성)
#   7. RK4 안정 여유 (확산항 강성)


rng = np.random.default_rng(1)
eps = np.finfo(float).eps


def t1_projector():
    e1, e2, worst_k = 0, 0, None
    for _ in range(2000):
        k = rng.integers(-50, 51, 3).astype(float)
        if not k.any():
            continue
        P = np.eye(3) - np.outer(k, k)/(k @ k)
        a = np.linalg.norm(P@P - P, 2)
        b = np.linalg.norm(P@k)/np.linalg.norm(k)
        if a > e1:
            e1, worst_k = a, k
        e2 = max(e2, b)
    return e1/eps, e2/eps, worst_k


def t2_triad_vs_fft(N=8):
    """1성분 스칼라 곱 (uv)^ : 직접 삼중항 합 O(M²) vs FFT O(M log M), 3D N³ 격자"""
    u = rng.standard_normal((N, N, N))
    v = rng.standard_normal((N, N, N))
    U, V = np.fft.fftn(u)/N**3, np.fft.fftn(v)/N**3
    ks = list(product(range(N), repeat=3))
    W = np.zeros((N, N, N), complex)
    t0 = time.time()
    for p in ks:
        Up = U[p]
        for q in ks:
            k = ((p[0]+q[0]) % N, (p[1]+q[1]) % N, (p[2]+q[2]) % N)
            W[k] += Up*V[q]
    td = time.time()-t0
    t0 = time.time()
    Wf = np.fft.fftn(u*v)/N**3
    tf = time.time()-t0
    M = N**3
    return np.max(np.abs(W-Wf))/np.max(np.abs(Wf)), M*M, int(3*M*math.log2(M)), td, tf


def t3_skew(N=24, trials=5):
    k1 = np.fft.fftfreq(N, 1/N)
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    Kv = np.array([KX, KY, KZ]); K2 = (Kv**2).sum(0); K2s = np.where(K2 == 0, 1, K2)
    dealias = (np.abs(KX) < N/3) & (np.abs(KY) < N/3) & (np.abs(KZ) < N/3)
    out = []
    for _ in range(trials):
        uh = np.array([np.fft.fftn(rng.standard_normal((N, N, N))) for _ in range(3)])*dealias
        uh -= Kv*(Kv*uh).sum(0)/K2s
        uu = np.real(np.array([np.fft.ifftn(f) for f in uh]))
        wh = 1j*np.array([KY*uh[2]-KZ*uh[1], KZ*uh[0]-KX*uh[2], KX*uh[1]-KY*uh[0]])
        ww = np.real(np.array([np.fft.ifftn(f) for f in wh]))
        cr = np.array([uu[1]*ww[2]-uu[2]*ww[1], uu[2]*ww[0]-uu[0]*ww[2], uu[0]*ww[1]-uu[1]*ww[0]])
        nl = np.array([np.fft.fftn(f) for f in cr])*dealias
        nl -= Kv*(Kv*nl).sum(0)/K2s
        ip = np.real(np.vdot(uh, nl))
        out.append(abs(ip)/(np.linalg.norm(uh)*np.linalg.norm(nl)))
    return max(out)


def t4_gap_sensitivity():
    th2 = math.sqrt(2)
    rows = []
    E = rng.standard_normal((2, 2)); E = (E+E.T)/2; E /= np.linalg.norm(E, 2)
    for (p, q) in cf_sqrt2(8):
        gap = abs(p - q*th2)
        lam = np.array([p, q*th2])          # 근-축퇴 두 고유값 (스케일 1)
        A = np.diag(lam)
        de = 1e-6
        w, V = np.linalg.eigh(A + de*E)
        idx = np.argsort(lam)
        # 원래 고유벡터 e_i 와의 각도
        ang = max(math.acos(min(1, abs(V[idx[i], i]))) for i in range(2))
        rows.append((p, q, gap, ang, de/gap))
    return rows


def t5_tridiag(k=math.hypot(1, 0.5)):
    rows = []
    for n in (50, 100, 200, 400, 800):
        h = 2/(n+1)
        a = -(2+(h*k)**2)
        T = np.diag(a*np.ones(n)) + np.diag(np.ones(n-1), 1) + np.diag(np.ones(n-1), -1)
        d = [a]
        for _ in range(n-1):
            d.append(a - 1/d[-1])
        d = np.array(d)
        rows.append((n, np.linalg.cond(T), np.min(np.abs(d)), np.max(np.abs(d)),
                     4/(h*h*(math.pi**2/4 + k*k))))
    return rows


def t6_os_condition(N=100, alpha=1.0, Re=1e4):
    """표준형 M = B⁻¹A 의 최불안정 고유값 조건수 κ = ‖x‖‖y‖/|yᴴx| (정규행렬이면 1)"""
    A, B, *_ = os_matrices(N, alpha, Re)
    M = np.linalg.solve(B, A)
    w, VL, VR = sla.eig(M, left=True, right=True)
    j = np.argmax(w.real)
    x, y = VR[:, j], VL[:, j]
    kappa = np.linalg.norm(x)*np.linalg.norm(y)/abs(np.vdot(y, x))
    return w[j], kappa, np.linalg.cond(VR)


def t7_rk4(N=32, nu=1/100, dt=0.005):
    kmax = N/3*math.sqrt(3)
    lam = nu*kmax**2
    return lam*dt, 2.785      # RK4 실축 안정한계 ≈ 2.785


def sec10_nla():
    r1, r2, wk = t1_projector()
    print(f"1) float64 사영 2000개: max‖P²-P‖₂ = {r1:.2f} ε,  max‖Pk‖/‖k‖ = {r2:.2f} ε  (정확 유리수: 0)")
    err, cd, cf, td, tf = t2_triad_vs_fft(8)
    print(f"2) 8³ 격자: 직접 삼중항합 vs FFT 상대차 {err:.2e},  연산량 {cd:,} vs ~{cf:,}  "
          f"(비 {cd/cf:.0f}),  시간 {td:.2f}s vs {tf*1e3:.2f}ms")
    print(f"3) 24³ 무작위장: max|<u,PN(u)>|/(‖u‖‖PN‖) = {t3_skew():.2e}")
    print("4) √2 수렴분수 고유값쌍, 섭동 ε=1e-6:  gap, 고유벡터 회전각, ε/gap")
    for p, q, g, a, b in t4_gap_sensitivity():
        print(f"   {p:4d}/{q:<4d} gap={g:.3e}  angle={a:.3e}  ε/gap={b:.3e}")
    print("5) 헬름홀츠 삼중대각: n, cond₂(T), min|피벗|, max|피벗|, 이론 cond≈4/(h²(π²/4+k²))")
    for n, c, dmin, dmax, cth in t5_tridiag():
        print(f"   n={n:4d}  cond={c:.3e}  pivot∈[{dmin:.4f},{dmax:.4f}]  이론={cth:.3e}")
    lam, kap, kV = t6_os_condition()
    print(f"6) OS (α=1,Re=1e4) 최불안정 σ={lam:.6f}: 고유값 조건수 κ={kap:.3e},  cond(V)={kV:.3e}")
    z, lim = t7_rk4()
    print(f"7) RK4: ν k_max² dt = {z:.4f}  (안정한계 {lim})")



##############################################################################
# 실행
##############################################################################
RUNS = {
    "1": ("1~5절 1D 채널", sec1_5),
    "7": ("7절 Orr–Sommerfeld", sec7),
    "8": ("8절 K vs Q quasi-linear", sec8),
    "9": ("9절 3D OS–Squire + 연분수", sec9),
    "10": ("10절 ATG + 수치선형대수", lambda: (sec10_atg(), sec10_nla())),
}

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    keys = args or list(RUNS)
    if "--quick" in sys.argv and not args:
        keys = [k for k in keys if k not in ("7", "8")]
    for k in keys:
        name, fn = RUNS[k]
        print(f"\n===== {name} =====", flush=True)
        t0 = time.time()
        fn()
        print(f"----- {time.time()-t0:.1f}s", flush=True)
