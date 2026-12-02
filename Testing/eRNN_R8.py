'''
eRNN_R8: versão única, equivalente à cadeia eRNN_R4 -> eRNN_R5 -> eRNN_R6 -> eRNN_R7.

Reúne em um só arquivo, sem herança, tudo o que estava distribuído nas quatro revisões:
    eRNN_R4 : implementação base (RFLO, aritmética intervalar, estado recorrente, transferência de parâmetros);
    eRNN_R5 : treino em malha fechada por repetição causal (cl_H, cl_eta, ClosedLoopFit);
    eRNN_R6 : máscara causal do erro em fit (mask);
    eRNN_R7 : protocolo do grânulo dos pesos em PredictIntr (protocol = 1 ou 2, WeightIntervalP).

Cada método foi copiado literalmente da revisão que o definia, na mesma ordem de operações, de modo que os
resultados são idênticos bit a bit (ver Testing/eRNN_R8_check.py). Com os padrões cl_H = 0, mask = None e
protocol = 1, o comportamento é o do eRNN_R4; os três recursos são independentes e podem ser ligados em
qualquer combinação.

Única diferença estrutural em relação à cadeia: fit tem UMA implementação (no eRNN_R6 o caminho com máscara
repetia o laço do eRNN_R4). Com mask = None o erro não é multiplicado por nada, e não apenas por um vetor de
uns, para que o caminho sem máscara seja exatamente o do eRNN_R4.
'''
import copy
from collections import deque
import numpy as np
from Functions.Utils_RTLO import Activation, dActivation


def XavierUniform(shape, sd):
    # Gerador local: não altera o estado global do np.random
    rng = np.random.default_rng(sd)
    n_in, n_out = shape
    limit = np.sqrt(6 / (n_in + n_out))
    return rng.uniform(-limit, limit, size=shape)


def WeightInterval(W, ep):
    # Grânulo do peso (protocolo 1 de Al-Hmouz et al., 2024, eq. 4):
    # [min(w(1-ε), w(1+ε)), max(w(1-ε), w(1+ε))], com ε ∈ [0, 1]
    if not 0 <= ep <= 1:
        raise ValueError('No protocolo 1, ε deve estar em [0, 1].')
    a, b = (1 - ep) * W, (1 + ep) * W
    return np.minimum(a, b), np.maximum(a, b)


def WeightIntervalP(W, ep, protocol=1):
    '''
    Grânulo intervalar dos pesos (Al-Hmouz et al., 2024, "Granular transfer learning"):
        protocol = 1 (eq. 4): [min(w(1-ε), w(1+ε)), max(w(1-ε), w(1+ε))], ε ∈ [0, 1];
        protocol = 2 (eq. 5): [min(w/(1+ε), w(1+ε)), max(w/(1+ε), w(1+ε))], ε >= 0.
    Nos dois protocolos o grânulo contém w, não muda de sinal e é encaixado em ε (ε1 < ε2 -> intervalo de ε1 contido no
    de ε2). O protocolo 2 é assimétrico: amplia por (1+ε) do lado oposto a zero e reduz por 1/(1+ε) do lado de zero.
    Com ε = 0, os dois devolvem [w, w] exatamente.
    '''
    if protocol == 1:
        return WeightInterval(W, ep)                 # eq. 4 (verifica ε ∈ [0, 1])
    if protocol == 2:
        if not ep >= 0: raise ValueError('No protocolo 2, ε deve ser >= 0.')
        a, b = W / (1 + ep), W * (1 + ep)
        return np.minimum(a, b), np.maximum(a, b)
    raise ValueError('protocol deve ser 1 (eq. 4) ou 2 (eq. 5).')


def IntervalMatVec(WL, WU, xL, xU):
    # Produto intervalar exato [WL, WU] @ [xL, xU]: para cada w_ij * x_j, mínimo e máximo dos
    # 4 produtos dos extremos; a soma preserva a inclusão (contém o produto de quaisquer pontos internos)
    c = np.stack([WL * xL, WL * xU, WU * xL, WU * xU])
    return c.min(axis=0).sum(axis=1), c.max(axis=0).sum(axis=1)


class eRNN:
    '''
    Deep leaky RNN trained online with RFLO eligibility traces (Murray, 2019).

    Layer l at step t (h^0(t) = x(t), [v;1] appends the bias input):
        u^l(t) = wR[l] h^l(t-1) + wI[l] [h^{l-1}(t); 1]
        h^l(t) = (1 - 1/τ) h^l(t-1) + φ(u^l(t))/τ
        y(t)   = wO h^L(t)

    feedback:
        'symmetric': learning signal of each layer is the true error
                     gradient within the current step
                     (ℓ^L = wO^T e, ℓ^l = wI[l+1][:, :-1]^T (φ'(u^{l+1}) ⊙ ℓ^{l+1}) / τ).
        'random'   : fixed random matrices ℓ^l = B^l e (RFLO + direct feedback alignment).

    ηS: [η_out, η_rec, η_in]; values >= 1 are read as exponents N -> 10^-N.

    nO   : length of the output window Z_k = [h_{k-nPast+1}, ..., h_k, h_{k+1}, ...] (past + future values).
    nPast: number of past samples at the start of the output window (mO in PrepareData).
           The one-step-ahead prediction h_{k+1} is output[nPast].
    mode : legacy argument (None = not used). Kept only for older AutoCloud versions that still pass it:
           'past'/0 -> one-step-ahead prediction is the last output (index nO - 1); 'ahead'/1 -> output[nPast].

    ---- recursos reunidos das revisões seguintes (desligados por padrão) ----

    1) Treino em malha fechada (eRNN_R5), por repetição causal (replay) de uma previsão livre.
       Motivação: fit treina sempre com entradas observadas (teacher forcing), mas a RUL vem de uma previsão
       recursiva longa, em que a RNN recebe as próprias previsões como entrada.
       ClosedLoopFit(next_input), chamado após fit no mesmo passo k:
         1) fit(xP, yR, t) guarda no buffer (até cl_H entradas): instante t, janela observada xP, estado hP ANTES
            do passo e o alvo um passo à frente yR[n] (= h_{t+1}, já conhecido quando fit é chamado);
         2) usa o trecho final contíguo do buffer (t_0, ..., t_{m-1}, 2 <= m <= cl_H), parte de x_{t_0} e do hP
            guardado em t_0 e roda m passos livres; a partir do 2º a entrada vem da previsão anterior
            (next_input(x, y_n), fornecido pelo AutoCloud);
         3) em cada passo livre: erro só na coordenada realimentada n, traços locais zerados (regra do fit, RFLO),
            variações acumuladas e aplicadas no fim, em média sobre os m passos e com η multiplicadas por cl_eta;
         4) o estado real (hP), os traços do fit e o buffer não são alterados pela repetição.
       Causal: todos os alvos (h_{t_i+1}, t_i <= k) são conhecidos no passo k. A previsão realimentada entra como
       constante (sem gradiente pela realimentação), como o RFLO já trunca o gradiente no tempo.
       cl_H = 0 (padrão): sem buffer nem repetição.

    2) Máscara causal do erro em fit (eRNN_R6):
       mask = None (padrão): erro em todas as coordenadas da janela de saída;
       mask = vetor 0/1 do tamanho da saída: e = yR - y é multiplicado por mask antes dos traços e das
              atualizações. Uso causal (AutoCloud_V7, causal=True): mask = 1 nas coordenadas já conhecidas no passo
              k (mO valores passados e h_{k+1}, índices 0..n) e 0 nos valores futuros h_{k+2..k+nO}. As coordenadas
              com mask = 0 não recebem gradiente (W_O) nem contribuem para os sinais de aprendizado das ocultas.
       A previsão recursiva da RUL, o modelo do erro (RLS) e a repetição em malha fechada usam apenas a
       coordenada n, que continua sendo treinada.

    3) Protocolo do grânulo dos pesos em PredictIntr (eRNN_R7):
       protocol = 1 (padrão): pesos [w(1-ε), w(1+ε)] (eq. 4; o que eRNN_R4/R5/R6 faziam, embora o docstring do R4
                    citasse o protocolo 2 por engano);  protocol = 2: pesos [w/(1+ε), w(1+ε)] (eq. 5).
       Com ep = 0 os dois dão pesos numéricos (resultado idêntico ao da predição pontual).
    '''

    def __init__(self, nI, nR, nO, ηS=None, τ=10, sd=42, mode=None, act='tanh',
                 feedback='symmetric', store_hist=False, nPast=0):

        if isinstance(nR, (int, np.integer)):
            self.nR = [int(nR)]
        else:
            self.nR = [int(n) for n in nR]
        self.nL = len(self.nR)

        if mode == 0: mode = 'past'
        elif mode == 1: mode = 'ahead'
        if act == 0: act = 'tanh'
        elif act == 1: act = 'relu'
        elif act == 2: act = 'sigmoid'
        if feedback not in ('symmetric', 'random'):
            raise ValueError("feedback deve ser 'symmetric' ou 'random'.")

        self.flw = mode
        self.act = act
        self.feedback = feedback
        self.store_hist = store_hist
        # Índice da predição um passo à frente: a janela de saída começa com nPast valores passados,
        # logo h_{k+1} está no índice nPast (modo legado 'past': último índice, nO - 1)
        if not 0 <= int(nPast) < nO:
            raise ValueError('nPast deve satisfazer 0 <= nPast < nO.')
        self.n = nO - 1 if mode == 'past' else int(nPast)
        self.k = 1
        self.nI, self.nO = nI + 1, nO

        # Cópia em float: não altera o objeto passado pelo chamador
        if ηS is None: ηS = [0.1, 0.1, 0.1]
        ηS = np.array(ηS, dtype=float).ravel()
        if ηS.size != 3:
            raise ValueError('ηS deve conter 3 taxas: [η_out, η_rec, η_in].')
        self.ηS = np.where(ηS >= 1, 10.0 ** (-ηS), ηS)

        self.τ = τ
        self.x = np.zeros(nI + 1)

        self.hP = [0.1 * np.ones(size) for size in self.nR]
        self.hP2 = [0.1 * np.ones(size) for size in self.nR]
        self.hL2 = [0.1 * np.ones(size) for size in self.nR]
        self.hU2 = [0.1 * np.ones(size) for size in self.nR]
        self.uP = [np.zeros(size) for size in self.nR]

        self.pS = [np.zeros((self.nR[l], self.nR[l])) for l in range(self.nL)]
        self.qS = [np.zeros((self.nR[l], (nI + 1) if l == 0 else (self.nR[l-1] + 1))) for l in range(self.nL)]

        self.wI = [XavierUniform([self.nR[0], nI + 1], sd=sd)]
        for l in range(1, self.nL):
            self.wI.append(XavierUniform([self.nR[l], self.nR[l-1] + 1], sd=sd + l))
        self.wR = [XavierUniform([self.nR[l], self.nR[l]], sd=sd - 1 + l) for l in range(self.nL)]
        self.wO = XavierUniform([nO, self.nR[-1]], sd=sd - 2)

        if feedback == 'random':
            self.BS = [XavierUniform([self.nR[l], nO], sd=sd - 3 + l) for l in range(self.nL)]
        else:
            self.BS = None

        self.wR_hist = [[] for _ in range(self.nL)]
        self.wI_hist = [[] for _ in range(self.nL)]
        self.wO_hist = []

        self.SetClosedLoop(0, 1.0)      # malha fechada desligada (eRNN_R4/R6)

    # ------------------------------------------------------------------ malha fechada (eRNN_R5)

    def SetClosedLoop(self, H, eta=1.0):
        '''Configura o treino em malha fechada: H = nº máximo de passos da repetição (0 = desligado);
        eta = multiplicador das taxas η nas atualizações da repetição.'''
        H = int(H)
        if H < 0: raise ValueError('cl_H deve ser >= 0.')
        if not eta >= 0: raise ValueError('cl_eta deve ser >= 0.')
        self.cl_H, self.cl_eta = H, float(eta)
        self.cl_buf = deque(maxlen=H) if H > 0 else None
        self.cl_err = np.nan          # erro absoluto médio da última repetição (diagnóstico)

    def ClearReplay(self):
        '''Esvazia o buffer da repetição (novo rolamento: as janelas do anterior não são contíguas às do novo).'''
        if self.cl_buf is not None: self.cl_buf.clear()

    # ------------------------------------------------------------------ treino

    def LearningSignals(self, eS, dφ):
        if self.feedback == 'random':
            return [B @ eS for B in self.BS]

        # Gradiente exato dentro do passo atual, propagado da saída às camadas inferiores
        lS = [None] * self.nL
        lS[-1] = self.wO.T @ eS
        for l in range(self.nL - 2, -1, -1):
            lS[l] = (self.wI[l+1][:, :-1].T @ (dφ[l+1] * lS[l+1])) / self.τ
        return lS

    def fit(self, xP, yR, t=None, mask=None):
        '''
        Um passo de treino com entrada observada (teacher forcing).
            t    : instante da amostra; com cl_H > 0, alimenta o buffer da repetição em malha fechada (eRNN_R5).
            mask : None (erro em todas as coordenadas) ou vetor 0/1 do tamanho da saída (eRNN_R6).
        '''
        if self.cl_H > 0 and t is not None:      # buffer da repetição: alvo h_{t+1} = yR[n]
            self.cl_buf.append((int(t), np.array(xP, dtype=float).copy(), [h.copy() for h in self.hP],
                                float(yR[self.n])))

        xP = np.append(xP, 1)
        η1, η2, η3 = self.ηS

        # Passagem direta (forward) através das camadas ocultas
        curr_in = xP
        new_in, new_uP, new_hP = [], [], []
        for l in range(self.nL):
            u = self.wR[l] @ self.hP[l] + self.wI[l] @ curr_in
            h = self.hP[l] * (1 - 1 / self.τ) + Activation(u, self.act) / self.τ
            new_in.append(curr_in)
            new_uP.append(u)
            new_hP.append(h)
            curr_in = np.append(h, 1)

        yP = self.wO @ new_hP[-1]
        eS = yR - yP
        if mask is not None:                     # coordenadas ainda não observadas não recebem gradiente
            eS = eS * np.asarray(mask, dtype=float)

        # Traços de elegibilidade com φ'(u(t)), h(t-1) e entrada no instante t
        dφ = [dActivation(u, self.act) for u in new_uP]
        for l in range(self.nL):
            self.pS[l] = np.outer(dφ[l], self.hP[l]) / self.τ + (1 - 1 / self.τ) * self.pS[l]
            self.qS[l] = np.outer(dφ[l], new_in[l]) / self.τ + (1 - 1 / self.τ) * self.qS[l]

        # Sinais de aprendizado calculados com os pesos anteriores à atualização
        lS = self.LearningSignals(eS, dφ)

        for l in range(self.nL):
            self.wR[l] += η2 * lS[l][:, None] * self.pS[l]
            self.wI[l] += η3 * lS[l][:, None] * self.qS[l]
        self.wO += η1 * np.outer(eS, new_hP[-1])

        if self.store_hist:
            for l in range(self.nL):
                self.wR_hist[l].append(self.wR[l].flatten())
                self.wI_hist[l].append(self.wI[l].flatten())
            self.wO_hist.append(self.wO.flatten())

        # Atualização de estados: pontual e intervalares avançam juntos para h(t)
        # (hL2/hU2 defasados em h(t-1) faziam o intervalo não conter a predição pontual)
        self.hP = [h.copy() for h in new_hP]
        self.Restore()
        self.uP = new_uP
        self.x = xP
        self.k += 1

    def ClosedLoopFit(self, next_input):
        '''Repetição em malha fechada sobre o trecho final contíguo do buffer (ver docstring da classe).'''
        if self.cl_H <= 0 or self.cl_buf is None or len(self.cl_buf) < 2: return
        buf = list(self.cl_buf)
        i0 = len(buf) - 1
        while i0 > 0 and buf[i0 - 1][0] == buf[i0][0] - 1: i0 -= 1
        seg = buf[i0:]
        m = len(seg)
        if m < 2: return

        η1, η2, η3 = self.ηS * self.cl_eta
        a = 1 - 1 / self.τ
        x = seg[0][1].copy()
        hP = [h.copy() for h in seg[0][2]]
        pS = [np.zeros_like(p) for p in self.pS]
        qS = [np.zeros_like(q) for q in self.qS]
        dWR = [np.zeros_like(w) for w in self.wR]
        dWI = [np.zeros_like(w) for w in self.wI]
        dWO = np.zeros_like(self.wO)
        errs = []
        for i, (_, _, _, target) in enumerate(seg):
            curr_in = np.append(x, 1)
            new_in, new_uP, new_hP = [], [], []
            for l in range(self.nL):
                u = self.wR[l] @ hP[l] + self.wI[l] @ curr_in
                h = hP[l] * a + Activation(u, self.act) / self.τ
                new_in.append(curr_in)
                new_uP.append(u)
                new_hP.append(h)
                curr_in = np.append(h, 1)
            y = self.wO @ new_hP[-1]
            eS = np.zeros(self.nO)
            eS[self.n] = target - y[self.n]          # erro apenas na coordenada realimentada (h_{t+1})
            errs.append(abs(eS[self.n]))
            dφ = [dActivation(u, self.act) for u in new_uP]
            for l in range(self.nL):
                pS[l] = np.outer(dφ[l], hP[l]) / self.τ + a * pS[l]
                qS[l] = np.outer(dφ[l], new_in[l]) / self.τ + a * qS[l]
            lS = self.LearningSignals(eS, dφ)
            for l in range(self.nL):
                dWR[l] += lS[l][:, None] * pS[l]
                dWI[l] += lS[l][:, None] * qS[l]
            dWO += np.outer(eS, new_hP[-1])
            hP = new_hP
            x = next_input(x, y[self.n])             # próxima entrada com a própria previsão (malha fechada)

        for l in range(self.nL):
            self.wR[l] += η2 * dWR[l] / m
            self.wI[l] += η3 * dWI[l] / m
        self.wO += η1 * dWO / m
        self.cl_err = float(np.mean(errs))

    # ------------------------------------------------------------------ estado recorrente

    def Step(self, xP):
        '''Passo direto (forward) sem aprendizado: avança o estado recorrente hP com a entrada xP, como fit,
        mas sem atualizar pesos nem traços de elegibilidade (modelo congelado, AutoCloud.Freeze).'''
        xP = np.append(xP, 1)
        curr_in, new_uP, new_hP = xP, [], []
        for l in range(self.nL):
            u = self.wR[l] @ self.hP[l] + self.wI[l] @ curr_in
            h = self.hP[l] * (1 - 1 / self.τ) + Activation(u, self.act) / self.τ
            new_uP.append(u)
            new_hP.append(h)
            curr_in = np.append(h, 1)
        self.hP = [h.copy() for h in new_hP]
        self.Restore()
        self.uP = new_uP
        self.x = xP
        self.k += 1

    def ResetState(self):
        '''Reinicia o estado recorrente (hP, hP2, hL2, hU2, uP, x) e os traços de elegibilidade (pS, qS) aos valores
        iniciais, mantendo os pesos (wR, wI, wO): início de uma nova série temporal (novo rolamento).'''
        self.hP = [0.1 * np.ones(size) for size in self.nR]
        self.Restore()
        self.uP = [np.zeros(size) for size in self.nR]
        self.pS = [np.zeros_like(p) for p in self.pS]
        self.qS = [np.zeros_like(q) for q in self.qS]
        self.x = np.zeros_like(self.x)

    def SettleState(self, xP, n_max=3000, tol=1e-9):
        '''
        Estado recorrente de equilíbrio para a entrada fixa xP (início de uma nova série temporal, novo rolamento):
            h* = (1 - 1/τ) h* + φ(wR h* + wI [h^{l-1}*; 1]) / τ   em todas as camadas,
        obtido iterando o passo direto (sem aprendizado) a partir do estado inicial (0.1), até max|Δh| < tol ou n_max
        iterações. Independe do estado deixado pela série anterior e usa apenas a primeira janela da nova série (causal).
        Traços de elegibilidade (pS, qS) zerados; pesos mantidos. Retorna (nº de iterações, max|Δh| final).
        '''
        self.ResetState()
        xP = np.append(xP, 1)
        dmax = np.inf
        for it in range(1, n_max + 1):
            curr_in, new_uP, new_hP = xP, [], []
            for l in range(self.nL):
                u = self.wR[l] @ self.hP[l] + self.wI[l] @ curr_in
                h = self.hP[l] * (1 - 1 / self.τ) + Activation(u, self.act) / self.τ
                new_uP.append(u)
                new_hP.append(h)
                curr_in = np.append(h, 1)
            dmax = max(float(np.max(np.abs(h1 - h0))) for h1, h0 in zip(new_hP, self.hP))
            self.hP, self.uP = new_hP, new_uP
            if not np.isfinite(dmax): raise FloatingPointError('SettleState: estado divergiu.')
            if dmax < tol: break
        self.x = xP
        self.Restore()
        return it, dmax

    # ------------------------------------------------------------------ predição

    def Advance(self, x):
        # Um passo livre a partir do estado de predição hP2 (avança hP2)
        curr_in = np.append(x, 1)
        for l in range(self.nL):
            hP = self.hP2[l]
            uP = (self.wR[l] @ hP) + (self.wI[l] @ curr_in)
            hP = hP * (1 - 1 / self.τ) + Activation(uP, self.act) / self.τ
            self.hP2[l] = hP
            curr_in = np.append(hP, 1)
        return self.wO @ self.hP2[-1]

    def Predict(self, x):
        return self.Advance(x)[self.n]

    def PredictionVector(self, x):
        return self.Advance(x)

    def PredictSingle(self, xP, show=False):
        return self.Advance(xP)[self.n]

    def PredictIntr(self, xP, xL, xU, ep, show=False, protocol=1):
        '''
        Predição granular de um passo com pesos intervalares (WeightIntervalP: protocol = 1, eq. 4, padrão; ou
        protocol = 2, eq. 5) e aritmética intervalar exata. Os produtos intervalares tomam mínimo e máximo dos
        produtos dos extremos; φ (tanh/sigmoid/relu) é não decrescente e a atualização com vazamento
        (1 - 1/τ)h + φ(u)/τ é não decrescente em h e em u (τ >= 1), logo os limites contêm a trajetória pontual em
        toda camada e passo: yL <= yP <= yU (isotonicidade da inclusão). Como os grânulos dos pesos são encaixados
        em ε, os intervalos de saída também são. O estado (hP2, hL2, hU2) avança: use Restore() antes de uma nova
        previsão a partir do estado atual.
        '''
        curr_inP = np.append(xP, 1)
        curr_inL = np.append(xL, 1)
        curr_inU = np.append(xU, 1)
        a = 1 - 1 / self.τ

        for l in range(self.nL):
            wR, wI = self.wR[l], self.wI[l]
            hP, hL, hU = self.hP2[l], self.hL2[l], self.hU2[l]
            wRL, wRU = WeightIntervalP(wR, ep, protocol)
            wIL, wIU = WeightIntervalP(wI, ep, protocol)

            uP = (wR @ hP) + (wI @ curr_inP)
            rL, rU = IntervalMatVec(wRL, wRU, hL, hU)
            iL, iU = IntervalMatVec(wIL, wIU, curr_inL, curr_inU)
            uL, uU = rL + iL, rU + iU

            hP = a * hP + Activation(uP, self.act) / self.τ
            hL = a * hL + Activation(uL, self.act) / self.τ
            hU = a * hU + Activation(uU, self.act) / self.τ

            self.hP2[l] = hP
            self.hL2[l] = hL
            self.hU2[l] = hU

            curr_inP = np.append(hP, 1)
            curr_inL = np.append(hL, 1)
            curr_inU = np.append(hU, 1)

        wOL, wOU = WeightIntervalP(self.wO, ep, protocol)
        yP = self.wO @ self.hP2[-1]
        yL, yU = IntervalMatVec(wOL, wOU, self.hL2[-1], self.hU2[-1])

        if show:
            print('-----------------')

        return np.array([yL[self.n], yP[self.n], yU[self.n]])

    def Restore(self):
        self.hP2 = [h.copy() for h in self.hP]
        self.hL2 = [h.copy() for h in self.hP]
        self.hU2 = [h.copy() for h in self.hP]

    # ------------------------------------------------------------------ transferência de parâmetros

    def ReturnParameters(self):
        # Cópia profunda: grânulos criados/fundidos a partir deste não compartilham pesos
        params = [self.wR, self.wI, self.pS, self.qS, self.hP, self.hP2, self.hL2, self.hU2, self.wO, self.x, self.uP]
        return copy.deepcopy(params)

    def ReceiveParameters(self, params):
        params = copy.deepcopy(list(params))
        if len(params) == 10:  # formato do eRNN_GD_R1 (sem uP)
            params.append([np.zeros(size) for size in self.nR])
        [self.wR, self.wI, self.pS, self.qS, self.hP, self.hP2, self.hL2, self.hU2, self.wO, self.x, self.uP] = params
