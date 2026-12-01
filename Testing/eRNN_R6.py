import numpy as np
from Testing import eRNN_R5 as _R5
from Testing.eRNN_R5 import *     # XavierUniform, WeightInterval, IntervalMatVec, Activation, dActivation


class eRNN(_R5.eRNN):
    '''
    eRNN_R5 (treino em malha fechada) + máscara causal do erro no fit.

    fit(xP, yR, t=None, mask=None):
        mask = None (padrão): igual ao eRNN_R5 / eRNN_R4 (erro em todas as coordenadas da janela de saída).
        mask = vetor 0/1 do tamanho da saída: o erro e = yR - y é multiplicado por mask antes dos traços e das
               atualizações. Uso causal (AutoCloud_V7, causal=True): mask = 1 nas coordenadas já conhecidas no passo k
               (mO valores passados e h_{k+1}, índices 0..n) e 0 nos valores futuros h_{k+2..k+nO}, ainda não
               observados. As coordenadas com mask = 0 não recebem gradiente (W_O) nem contribuem para os sinais de
               aprendizado das camadas ocultas.
    A previsão recursiva da RUL, o modelo do erro (RLS) e a repetição em malha fechada usam apenas a coordenada n,
    que continua sendo treinada.
    '''

    def fit(self, xP, yR, t=None, mask=None):
        if mask is None:                          # caminho do eRNN_R5 (inalterado)
            return super().fit(xP, yR, t)
        mask = np.asarray(mask, dtype=float)
        if self.cl_H > 0 and t is not None:      # buffer da repetição (como no eRNN_R5): alvo h_{t+1} = yR[n]
            self.cl_buf.append((int(t), np.array(xP, dtype=float).copy(), [h.copy() for h in self.hP],
                                float(yR[self.n])))
        # mesmo procedimento de eRNN_R4.fit, com o erro mascarado
        xP = np.append(xP, 1)
        η1, η2, η3 = self.ηS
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
        eS = (yR - yP) * mask
        dφ = [dActivation(u, self.act) for u in new_uP]
        for l in range(self.nL):
            self.pS[l] = np.outer(dφ[l], self.hP[l]) / self.τ + (1 - 1 / self.τ) * self.pS[l]
            self.qS[l] = np.outer(dφ[l], new_in[l]) / self.τ + (1 - 1 / self.τ) * self.qS[l]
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
        self.hP = [h.copy() for h in new_hP]
        self.Restore()
        self.uP = new_uP
        self.x = xP
        self.k += 1
