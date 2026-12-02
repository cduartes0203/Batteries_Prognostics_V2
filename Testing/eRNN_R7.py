import numpy as np
from Testing import eRNN_R6 as _R6
from Testing.eRNN_R6 import *     # XavierUniform, WeightInterval, IntervalMatVec, Activation, dActivation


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
        return WeightInterval(W, ep)                 # eRNN_R4: eq. 4 (verifica ε ∈ [0, 1])
    if protocol == 2:
        if not ep >= 0: raise ValueError('No protocolo 2, ε deve ser >= 0.')
        a, b = W / (1 + ep), W * (1 + ep)
        return np.minimum(a, b), np.maximum(a, b)
    raise ValueError('protocol deve ser 1 (eq. 4) ou 2 (eq. 5).')


class eRNN(_R6.eRNN):
    '''
    eRNN_R6 (malha fechada + máscara causal) + escolha do protocolo do grânulo dos pesos em PredictIntr.

    PredictIntr(xP, xL, xU, ep, show=False, protocol=1):
        protocol = 1: pesos [w(1-ε), w(1+ε)] (eq. 4; igual ao eRNN_R4/R5/R6, cujo docstring citava o protocolo 2 por
                      engano); protocol = 2: pesos [w/(1+ε), w(1+ε)] (eq. 5).
        Com ep = 0 os dois protocolos dão pesos numéricos: resultado idêntico ao eRNN_R6.
    Produtos intervalares exatos (IntervalMatVec) e φ não decrescente: yL <= yP <= yU (isotonicidade da inclusão) e,
    como os grânulos dos pesos são encaixados em ε, os intervalos de saída também são encaixados em ε.
    O estado (hP2, hL2, hU2) avança como no eRNN_R4: use Restore() antes de uma nova previsão a partir do estado atual.
    '''

    def PredictIntr(self, xP, xL, xU, ep, show=False, protocol=1):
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
