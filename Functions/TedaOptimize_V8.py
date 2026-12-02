'''
TedaOptimize_V8: TedaOptimize_V7 com SimSeq sobre o AutoCloud_V8 (protocolo de granularidade do rho selecionável).
    - SimSeq: mesmo procedimento do V7, com AutoCloud_V8; rho_protocol vai em rho_kw (ou em model_kw), ex.:
          SimSeq(params, data, ..., rho=0.05, rho_kw=dict(rho_mode='grid', rho_protocol=2, rho_min=1e-3, rho_max=1.0))
      Com rho_protocol = 3 (padrão), resultados idênticos ao SimSeq do V7.
    - Demais funções (OptimizeSeq, SeqTable, RowParams, ConfigFromPath, OptimizeRho, RhoTable, BestRho, ...): as do V7.
      O protocolo não altera as predições pontuais, logo OptimizeSeq (WAPE_RUL/WAPE_HI) é o mesmo para qualquer
      protocolo. OptimizeRho/RhoReplay reproduzem apenas o protocolo 3 (a repetição usa o erro estimado do RLS).
'''
import numpy as np
from Functions.TedaOptimize_V7 import *
from Functions.TedaOptimize_V7 import __all__ as _ALL7
from Functions.AutoCloud_V8 import AutoCloud, RefEoL
from Functions.Utils import PrepareData

__all__ = list(_ALL7)


def SimSeq(params, data, state='keep', mode_rul='interval', rho=0.1, intr_state='carry',
           eol=0.3, w=1, feedback='symmetric', wtaG=False, wtaP=False, store=True, on_end=None, rho_kw=None,
           cl_kw=None, model_kw=None):
    '''
    Simula uma sequência de rolamentos com parâmetros fixos, no mesmo procedimento de OptimizeSeq:
        1º rolamento até o EoL (SimGranularRUL); antes de cada rolamento seguinte, teda.restart(ref, state, Y[0]).
    params  : [m, nI, nR, nO, mO, N1, N2, N3, τ, act] (ParseParams/BestParams).
    data    : lista ordenada de (nome, RS, HI).
    mode_rul: 'interval' (RUL e HI intervalares, com rho e intr_state) ou 'single' (apenas pontuais).
    rho     : rho estático (rho_mode='static') ou valor inicial da atualização online.
    rho_kw  : None (rho estático) ou dicionário com rho_mode ('static', 'grid', 'grad', 'conformal') e os parâmetros da
              atualização (rho_min, rho_max, sp_range, rho_n, rho_lam, rho_eta, rho_T, rho_beta, rho_kappa, rho_alpha),
              repassado ao AutoCloud_V5. O rho e o estado da atualização continuam de um rolamento para o seguinte.
    on_end  : função opcional on_end(teda, nome, i) chamada ao fim de cada rolamento (gráficos, registros).
    cl_kw   : None (sem malha fechada) ou dict(cl_H=..., cl_eta=..., cl_every=...), repassado ao AutoCloud_V8.
    model_kw: None (padrões do V7 = V6) ou dict(causal=..., hi_gran=..., wtaP_train=...), repassado ao AutoCloud_V8.
    rho_kw  : pode conter rho_protocol (AutoCloud_V8): 3 (padrão, saída, eq. 10), 1 ou 2 (pesos, eq. 4 ou 5).
    Retorna (teda, linhas): o modelo ao fim da sequência e uma lista com as métricas finais de cada rolamento.
    '''
    m, nI, nR, nO, mO, N1, N2, N3, τ, act = params
    teda, rows = None, []
    for i, (nm, RS_b, HI_b) in enumerate(data):
        sig = np.asarray(HI_b, dtype=float).ravel()
        X, Y, Z, kX = PrepareData(RS_b, HI_b, w, nI, nO, mO)
        ref, J, L = RefEoL(sig, eol, kX)
        if i == 0:
            teda = AutoCloud(m=m, nI=nI, nR=nR, nO=nO, mO=mO, ηS=[N1, N2, N3], tau=τ, eol=eol, ref=ref, act=act,
                             wtaG=wtaG, wtaP=wtaP, store=store, feedback=feedback, rho=rho, intr_state=intr_state,
                             **(rho_kw or {}), **(cl_kw or {}), **(model_kw or {}))
        else:
            teda.restart(ref, state=state, x0=Y[0])
        teda.SimGranularRUL(J, L, X, Y, Z, mode_rul)
        rows.append(dict(ordem=i + 1, rolamento=nm, passos=len(teda.rulP), granulos=len(teda.c),
                         WAPE_RUL=float(teda.wape_RUL), WAPE_HI=float(teda.wape_HI),
                         V_HI=float(teda.V), cov_HI=float(teda.cov), sp_HI=float(teda.sp),
                         rho_ini=float(teda.rho_hist[0]) if len(teda.rho_hist) else float('nan'),
                         rho_fim=float(teda.rho_hist[-1]) if len(teda.rho_hist) else float('nan')))
        if on_end is not None: on_end(teda, nm, i + 1)
    return teda, rows
