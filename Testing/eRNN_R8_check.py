'''
Teste de equivalência: Testing/eRNN_R8.py (versão única) x a cadeia eRNN_R4 -> R5 -> R6 -> R7.

Para cada configuração, duas instâncias (uma da revisão da cadeia, outra do eRNN_R8) recebem a MESMA semente e a
MESMA sequência de entradas; ao fim comparam-se, bit a bit (np.array_equal, sem tolerância), todos os pesos
(wR, wI, wO), os traços de elegibilidade (pS, qS), o estado recorrente (hP, hP2, hL2, hU2, uP, x) e todas as
saídas coletadas (Predict e PredictIntr).

Configurações (cada recurso desligado deve reproduzir a revisão anterior):
    1. base .............. cl_H = 0, mask = None, ep = 0       -> eRNN_R4
    2. intervalo ......... ep > 0, protocol = 1                -> eRNN_R4
    3. malha fechada ..... cl_H = 4, cl_eta = 0.5              -> eRNN_R5
    4. máscara causal .... mask = [1...1, 0...0]               -> eRNN_R6
    5. protocolo 2 ....... PredictIntr(protocol=2)             -> eRNN_R7
    6. tudo ligado ....... malha fechada + máscara + protocolo 2, 3 camadas, feedback='random' -> eRNN_R7

Uso (a partir da pasta principal):  .venv\\Scripts\\python.exe -X utf8 Testing\\eRNN_R8_check.py
'''
import os
import sys
import copy
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))

from Testing import eRNN_R4, eRNN_R5, eRNN_R6, eRNN_R7, eRNN_R8      # noqa: E402

SD, NI, NO, NPAST, TAU = 42, 5, 6, 2, 10
ETA = [3, 3, 3]


def Entradas(n_steps, nI, nO, seed=7):
    '''Sequência determinística de janelas de entrada e de alvos (não depende do modelo).'''
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(n_steps, nI))
    Y = rng.uniform(-1, 1, size=(n_steps, nO))
    return X, Y


def NextInput(x, y):
    '''Realimentação usada na malha fechada: desloca a janela e insere a previsão (como o AutoCloud faz).'''
    return np.append(x[1:], y)


def Rodar(cls, nR, feedback, cl, mask, ep, protocol, n_steps=25):
    '''Executa o mesmo roteiro em uma classe eRNN e devolve (modelo, saídas coletadas).'''
    net = cls(NI, nR, NO, ηS=ETA, τ=TAU, sd=SD, act='tanh', feedback=feedback, nPast=NPAST)
    X, Y = Entradas(n_steps, NI, NO)
    outs = []

    if cl is not None:
        net.SetClosedLoop(*cl)

    for k in range(n_steps):
        # fit: assinaturas diferem entre as revisões (R4 não tem t nem mask; R5 tem t; R6/R7/R8 têm os dois)
        kw = {}
        if cls is not eRNN_R4.eRNN:
            kw['t'] = k
            if cls is not eRNN_R5.eRNN and mask is not None:
                kw['mask'] = mask
        net.fit(X[k], Y[k], **kw)

        if cl is not None and hasattr(net, 'ClosedLoopFit'):
            net.ClosedLoopFit(NextInput)

        net.Restore()
        outs.append(np.atleast_1d(net.Predict(X[k])))
        net.Restore()
        if protocol is None:
            outs.append(net.PredictIntr(X[k], X[k] - 0.05, X[k] + 0.05, ep))
        else:
            outs.append(net.PredictIntr(X[k], X[k] - 0.05, X[k] + 0.05, ep, protocol=protocol))

    # ResetState + SettleState em uma CÓPIA: o estado de net (com traços pS/qS preenchidos) é preservado para a
    # comparação, e o resultado do equilíbrio entra nas saídas comparadas
    aux = copy.deepcopy(net)
    it, dmax = aux.SettleState(X[0])
    outs.append(np.array([float(it), float(dmax)]))
    outs.extend(np.atleast_1d(h) for h in aux.hP)
    return net, np.concatenate(outs)


def Comparar(a, b):
    '''Lista dos atributos que diferem entre dois modelos (comparação exata).'''
    ruim = []
    for nome in ['wO', 'x']:
        if not np.array_equal(np.asarray(getattr(a, nome)), np.asarray(getattr(b, nome))): ruim.append(nome)
    for nome in ['wR', 'wI', 'pS', 'qS', 'hP', 'hP2', 'hL2', 'hU2', 'uP']:
        for l, (u, v) in enumerate(zip(getattr(a, nome), getattr(b, nome))):
            if not np.array_equal(np.asarray(u), np.asarray(v)): ruim.append(f'{nome}[{l}]')
    if a.k != b.k: ruim.append('k')
    return ruim


CASOS = [
    # nome,              revisão de referência, nR,        feedback,     cl,          mask,  ep,   protocol
    ('1. base',          eRNN_R4.eRNN, [8],       'symmetric', None,        None,  0.0,  None),
    ('2. intervalo',     eRNN_R4.eRNN, [8],       'symmetric', None,        None,  0.20, None),
    ('3. malha fechada', eRNN_R5.eRNN, [8],       'symmetric', (4, 0.5),    None,  0.10, None),
    ('4. mascara',       eRNN_R6.eRNN, [8],       'symmetric', None,        'mask', 0.10, None),
    ('5. protocolo 2',   eRNN_R7.eRNN, [8],       'symmetric', None,        None,  0.30, 2),
    ('6. tudo',          eRNN_R7.eRNN, [6, 5, 4], 'random',    (4, 0.5),    'mask', 0.25, 2),
]

if __name__ == '__main__':
    mask = np.zeros(NO); mask[:NPAST + 1] = 1.0        # causal: 1 em 0..n (passados e h_{k+1}), 0 no futuro
    print(f'eRNN_R8 x cadeia R4->R7  |  nI={NI} nO={NO} nPast={NPAST} tau={TAU} sd={SD}\n')
    falhas = 0
    for nome, ref_cls, nR, fb, cl, mk, ep, protocol in CASOS:
        mk = mask if mk == 'mask' else None
        ref, out_ref = Rodar(ref_cls, nR, fb, cl, mk, ep, protocol)
        new, out_new = Rodar(eRNN_R8.eRNN, nR, fb, cl, mk, ep, protocol)
        ruim = Comparar(ref, new)
        iguais = np.array_equal(out_ref, out_new)
        ok = iguais and not ruim
        falhas += not ok
        dif = '' if iguais else f' | max|dif| nas saidas: {np.max(np.abs(out_ref - out_new)):.3e}'
        print(f'  {nome:18s} vs {ref_cls.__module__.split(".")[-1]:8s} '
              f'[{"OK" if ok else "FALHOU"}] saidas {"identicas" if iguais else "DIFERENTES"}'
              f' ({out_ref.size} valores), estado {"identico" if not ruim else "DIFERE em " + ", ".join(ruim)}{dif}')

    print(f'\n{len(CASOS) - falhas}/{len(CASOS)} configuracoes identicas bit a bit.')
    sys.exit(1 if falhas else 0)
