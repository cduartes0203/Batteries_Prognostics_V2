'''
Otimização (Optuna) do AutoCloud_V8 (rho estático ou dinâmico; treino em malha fechada; treino causal; HI na
granulação; protocolo de granularidade do rho) em uma sequência de um ou mais rolamentos (um rolamento pode se
repetir na sequência).

    OptimizeSeq : rolamentos assimilados em sequência pelo mesmo modelo (AutoCloud.restart entre rolamentos); com um
                  único rolamento em data, otimização de um rolamento (substitui a antiga função Optimize).
                  mode='single': minimiza a média (ou soma) de WAPE_RUL*WAPE_HI final de cada rolamento;
                  mode='multi' : minimiza separadamente F_RUL = média (ou soma) de WAPE_RUL e F_HI = média (ou soma)
                                 de WAPE_HI (otimização multiobjetivo, frente de Pareto). WAPE sem normalização.
    SeqTable    : Optimization.csv reconstruído do banco (n_best melhores por nº de camadas).
    ParetoTable : mode='multi': todos os trials, com os objetivos e a frente de Pareto (gráfico da frente).
    BestParams  : melhor linha de um Optimization.csv no formato de ParseParams.
    BestParamsW : idem, com a janela w da mesma linha: (params, w).
    SimSeq      : simulação final de uma sequência de rolamentos com parâmetros fixos (mesmo procedimento de OptimizeSeq),
                  com rho estático ou dinâmico (rho_kw: rho_mode e parâmetros da atualização, ver AutoCloud_V5).
    OptimizeRho : otimização do rho (estático ou dinâmico) com o modelo FIXO encontrado por OptimizeSeq: maximiza
                  V = média(cov)*média(sp) do intervalo do HI (ou da RUL, oráculo); resultados em <instância>/rho/.
    RhoTable    : rho/Optimization.csv reconstruído do banco.   BestRho: melhor (rho, rho_kw) para SimSeq.
    RhoReplay   : atualização do rho repetida sobre as séries de uma simulação (sem simular o modelo).

nLS = [min, max] executa n_study sessões de n_trials trials para CADA nº de camadas.
Uso no notebook (na pasta principal): from Functions.TedaOptimize_V8 import *

Cadeia de módulos: AutoCloud_V8 -> DataCloud_V8 -> Testing/eRNN_R8 (versão única do eRNN: R4 + R5 + R6 + R7 em um
só arquivo, sem herança; idêntica bit a bit à cadeia R4->R7, ver Testing/eRNN_R8_check.py).

Mudanças em relação à V7:
    - arquivo completo (não mais um delta por 'from TedaOptimize_V7 import *'): TODAS as funções passam a usar o
      AutoCloud_V8, inclusive OptimizeSeq, OptimizeRho e RhoReplay. A versão anterior do V8 redefinia apenas SimSeq,
      de modo que a otimização continuava no AutoCloud_V7. O procedimento e os resultados são os mesmos do V7
      (ver a verificação de equivalência), já que os recursos novos vêm desligados por padrão;
    - rho_protocol (AutoCloud_V8) pode ser passado em rho_kw (ou em model_kw) de SimSeq, OptimizeSeq e OptimizeRho:
      3 (padrão, granularidade na saída, eq. 10) reproduz o V7; 1 ou 2 aplicam o grânulo aos pesos (eq. 4 ou 5).
      O protocolo não altera as predições pontuais, logo OptimizeSeq (WAPE_RUL/WAPE_HI) é o mesmo para qualquer
      protocolo. OptimizeRho(rho_protocol=...) otimiza o rho de qualquer protocolo: 3 com RhoReplay (erro estimado
      do RLS); 1 e 2 com RhoReplayW (limites L(ε)/U(ε) do HI gravados na grade de ε em uma simulação única).

Mudanças da V7 em relação à V6:
    - usa AutoCloud_V7; model_kw = dict(causal, hi_gran, wtaP_train) em OptimizeSeq, SimSeq e OptimizeRho, repassado
      ao AutoCloud_V7 (None: padrões do V7 = comportamento do V6). Em OptimizeSeq, teda.run(X_k, Y_k): com hi_gran > 0 o
      HI atual entra na granulação. model_kw entra no identificador do modelo dos estudos do rho (_RhoPid);
    - agg='max': o objetivo de cada trial é o PIOR rolamento da sequência (max_b), em vez da média ou da soma: um
      rolamento muito bom não compensa outro ruim (ex.: 2ª passagem pelo mesmo rolamento). Estudos seqmax_/mseqmax_;
    - poda por limiares configurável: prune_rul e prune_hi (padrão 0.6 e 0.3, como na V6) e prune_from = índice do
      primeiro rolamento da sequência em que os limiares valem (padrão 0, todos; ex.: 1 = só a partir do 2º);
    - ConfigFromPath lê também <instância>/config.json (gravado pelo TedaOpt_R9: causal, hi_gran, wtaP_train,
      cl_every) e aceita rolamentos repetidos no nome da pasta (B1_1-B1_1r2).

Mudanças da V6 em relação à V5:
    - usa AutoCloud_V6 (RNNs eRNN_R5, com treino em malha fechada opcional: cl_H, cl_eta, cl_every);
    - OptimizeSeq, SimSeq e OptimizeRho recebem cl_kw = None (padrão: sem malha fechada, resultados idênticos à V5)
      ou dict(cl_H=..., cl_eta=..., cl_every=...), repassado ao AutoCloud_V6. Os parâmetros da malha fechada são
      FIXOS (não otimizados). O nome dos estudos de OptimizeSeq não inclui cl_kw: use uma instância (pasta/banco)
      separada para cada configuração; nos estudos do rho, cl_kw entra no identificador do modelo (_RhoPid);
    - OptimizeSeq(clHS=[min, max], clEtaS=[min, max]): cl_H (inteiro) e cl_eta (grade de 0.005, exata com as 3 casas
      decimais do Optimization.csv) entram no espaço de busca; sem faixa, o valor de cl_kw fica fixo (padrão: cl_H = 0,
      cl_eta = 1.0). Os dois são sempre registrados como parâmetros do trial (como w) e o Optimization.csv ganha as
      colunas cl_H e cl_eta logo após w (as 10 primeiras colunas de parâmetros não mudam: BestParams/BestParamsW
      continuam compatíveis). cl_every não é otimizado (fixo em cl_kw);
    - BestParamsCL: (params, w, cl_kw) da melhor linha; OptimizeRho com csv_path usa o cl_H/cl_eta da linha;
    - RowParams: (params, w, cl_kw) de qualquer linha (ou da melhor) de um Optimization.csv, para uso nos notebooks;
      ConfigFromPath: state, feedback, wtaG e wtaP da otimização, lidos do nome da pasta da instância.

Mudanças da V5 em relação à V4_8:
    - usa AutoCloud_V5 (rho_mode 'static', 'grid', 'grad' ou 'conformal'). As predições pontuais não dependem do rho:
      OptimizeSeq (RUL pontual, WAPE_RUL e WAPE_HI) dá os mesmos resultados da V4_8 e não recebe parâmetros do rho;
      o rho (estático ou dinâmico) entra na simulação final (SimSeq, rho e rho_kw) e nos intervalos do HI e da RUL;
    - função Optimize removida: OptimizeSeq com data = [(nome, RS, HI)] (um rolamento) otimiza um único rolamento
      (pasta <FileName>_<B1_1>_restart_...; com um rolamento o restart não ocorre), com o objetivo de OptimizeSeq
      (mode='single': WAPE_RUL*WAPE_HI; mode='multi': WAPE_RUL e WAPE_HI), e não WAPE_RUL + WAPE_HI como Optimize;
    - otimização em duas etapas: OptimizeSeq (parâmetros do modelo: WAPE_RUL e WAPE_HI) e depois OptimizeRho
      (parâmetros do rho, com o modelo fixo; mesmo optuna.db da instância, tabela em <instância>/rho/);
    - SimSeq(rho_kw=None): dicionário com rho_mode e os parâmetros da atualização online do rho, repassado ao
      AutoCloud_V5; métricas por rolamento incluem rho_ini e rho_fim (rho usado no 1º e no último passo).

Mudanças da V4_8 em relação à V4_7:
    - a janela do DSI em X_k (w, PrepareData) também pode ser otimizada: wS = [min, max] (inteiros >= 1).
      wS = None (padrão) mantém w fixo (w = 1 por padrão), como na V4_7. Em ambos os casos w é registrado no banco
      como parâmetro do trial ('w', fixo quando wS = None, como n_layers), de modo que as combinações repetidas
      (_Key) e as tabelas consideram w;
    - Optimization.csv ganha a coluna 'w' logo após 'activation' (as 10 primeiras colunas de parâmetros não mudam:
      BestParams continua compatível); BestParamsW devolve também o w da melhor linha;
    - OptimizeSeq(worker, n_workers): vários processos no MESMO estudo (mesmo optuna.db), com semente por worker,
      TPE com constant_liar, combinações repetidas verificadas também nos trials dos outros workers e patience
      zerada por melhora de qualquer worker. Com worker = 0 e n_workers = 1 (padrão), igual à versão anterior.

Mudanças da V4_7 em relação à V4_6:
    - a semente do sampler de cada sessão (_Seed) depende também do nº de trials já armazenados no estudo (n_prev).
      Retomar um estudo com o mesmo OptSeed gera uma sequência nova (sem repetir as sugestões aleatórias da execução
      anterior) e continua reprodutível para o mesmo estado do banco;
    - combinação de parâmetros já testada no estudo (nesta execução ou em anteriores) não é simulada de novo:
      o trial reutiliza o resultado armazenado (_Seen, _Track, _Repeat).
'''
import os
import time
import numpy as np
import pandas as pd
import optuna
from optuna.exceptions import TrialPruned
from Functions.AutoCloud_V8 import AutoCloud, RefEoL   # -> DataCloud_V8 -> Testing/eRNN_R8
from Functions.Utils import PrepareData, ParseParams
from Functions.Utils_OPT_R2 import EarlyStoppingCallback, SelSampler, ProcessStart, ParetoFront

__all__ = ['OptimizeSeq', 'SeqTable', 'ParetoTable', 'BestParams', 'BestParamsW', 'BestParamsCL', 'RowParams',
           'ConfigFromPath', 'SimSeq', 'OptimizeRho', 'RhoTable', 'BestRho', 'RhoReplay', 'RhoReplayW']


def _WRange(w, wS):
    # Faixa da janela w do DSI: wS = [min, max]; None -> w fixo ([w, w], registrado no banco como n_layers)
    if wS is None: wS = [int(w), int(w)]
    wS = [int(wS[0]), int(wS[1])]
    if not 1 <= wS[0] <= wS[1]: raise ValueError(f'wS inválido: requer 1 <= min <= max (recebido {wS}).')
    return wS


def _Storage(db_path, timeout=300, tries=10):
    # Banco SQLite do Optuna. timeout (s): espera pelo bloqueio do arquivo quando vários processos (janelas em paralelo)
    # gravam no mesmo banco, em vez de falhar com 'database is locked'. Banco novo aberto ao mesmo tempo por vários
    # processos: a criação das tabelas pode colidir ('table ... already exists'); nova tentativa encontra o banco pronto
    url = 'sqlite:///' + db_path.replace(os.sep, '/')
    for i in range(tries):
        try:
            return optuna.storages.RDBStorage(url, engine_kwargs={'connect_args': {'timeout': timeout}})
        except Exception:
            if i == tries - 1: raise
            time.sleep(1 + i)


def _Complete(study):
    return [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]


def _Seed(OptSeed, nL, i, study_name, storage, worker=0):
    '''
    Semente do sampler da sessão i do nL. None se OptSeed é None (sequência diferente a cada execução).
    Combina (OptSeed, nL, i, n_prev[, worker]) com np.random.SeedSequence, n_prev = nº de trials já armazenados no
    estudo (0 se o estudo ainda não existe). Assim:
        - sessões e nº de camadas diferentes recebem sementes independentes (sem colisões como OptSeed + 100);
        - retomar o estudo com o mesmo OptSeed não repete as sugestões aleatórias da execução anterior
          (n_prev mudou), o que ocorria na V4_6 com RandomSampler e na fase inicial do TPE/GP;
        - workers do mesmo estudo (processos em paralelo, worker = 0, 1, ...) que começam juntos veem o mesmo n_prev;
          o nº do worker os separa (worker 0 mantém a semente de uma execução com um único processo);
        - o resultado é reprodutível para o mesmo OptSeed e o mesmo estado do banco.
    Retorna (seed, n_prev). Chamar depois de OptReset (estudo apagado -> n_prev = 0).
    '''
    try:
        n_prev = len(storage.get_all_trials(storage.get_study_id_from_name(study_name), deepcopy=False))
    except KeyError:
        n_prev = 0
    if OptSeed is None: return None, n_prev
    key = [int(OptSeed), int(nL), int(i), n_prev] + ([int(worker)] if worker else [])
    return int(np.random.SeedSequence(key).generate_state(1)[0]), n_prev


def _Sampler(mode, seed, n_workers=1):
    # SelSampler; com vários workers no mesmo estudo, o TPE usa constant_liar: os trials em execução nos outros
    # processos entram no modelo com um valor pessimista, o que evita que todos sugiram a mesma região ao mesmo tempo
    if n_workers > 1 and mode is not None and str(mode).lower() == 'tpe':
        return optuna.samplers.TPESampler(multivariate=True, group=True, n_startup_trials=1000, seed=seed,
                                          constant_liar=True)
    return SelSampler(mode=mode, seed=seed)


# Combinações já testadas. A nova semente (_Seed) evita repetir a SEQUÊNCIA de sugestões da execução anterior, mas o
# sampler ainda pode sugerir, por acaso, uma combinação já avaliada (espaço inteiro, TPE concentrado na região boa).
# Como o objetivo é determinístico (sementes fixas nas RNNs), a combinação repetida não é simulada de novo:
#   COMPLETE anterior -> o trial novo recebe o mesmo valor e os mesmos user_attrs (WAPE_RUL_<b>, WAPE_HI_<b>);
#   PRUNED anterior   -> o trial novo é podado (mesmos limiares; a decisão do Hyperband poderia variar, mas é aceita).
# O trial repetido fica no banco com user_attr 'repetido_de' = nº do trial original; SeqTable já ignora conjuntos
# de parâmetros repetidos.
_DONE_STATES = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)


def _Key(params):
    return tuple(sorted(params.items()))


def _Seen(study):
    seen = {}
    for t in study.get_trials(deepcopy=False, states=_DONE_STATES):
        if 'repetido_de' not in t.user_attrs: seen.setdefault(_Key(t.params), t)
    return seen


def _Track(seen):
    # Callback: acrescenta cada trial concluído/podado desta execução ao dicionário de combinações testadas
    def cb(study, t):
        if t.state in _DONE_STATES and 'repetido_de' not in t.user_attrs: seen.setdefault(_Key(t.params), t)
    return cb


def _Repeat(trial, prev):
    trial.set_user_attr('repetido_de', prev.number)
    if prev.state == optuna.trial.TrialState.PRUNED: raise TrialPruned()
    for k, v in prev.user_attrs.items(): trial.set_user_attr(k, v)
    return tuple(prev.values) if len(prev.values) > 1 else prev.value   # mode='multi': os dois objetivos


def _Score(t):
    # Valor escalar de um trial concluído: o objetivo (mode='single') ou a soma dos dois objetivos normalizados
    # (mode='multi'; o trial de menor soma pertence à frente de Pareto). Mesmo critério do EarlyStoppingCallback.
    return float(sum(t.values))


def _ParetoMask(R, H):
    # Pontos não dominados (minimização de R e H): varredura em ordem crescente de R (empates por H);
    # pontos idênticos a um ponto da frente também ficam na frente
    R, H = np.asarray(R, dtype=float), np.asarray(H, dtype=float)
    front = np.zeros(len(R), dtype=bool)
    best, last = np.inf, None
    for i in np.lexsort((H, R)):
        if H[i] < best: front[i], best, last = True, H[i], (R[i], H[i])
        elif (R[i], H[i]) == last: front[i] = True
    return front


def _Lookup(seen, trial, n_workers):
    # Combinação já testada? Com vários workers no mesmo estudo, os trials concluídos pelos outros processos só estão
    # no banco: na falta no dicionário local, relê o estudo (uma consulta por trial novo) antes de simular
    key = _Key(trial.params)
    prev = seen.get(key)
    if prev is None and n_workers > 1:
        seen.update({k: t for k, t in _Seen(trial.study).items() if k not in seen})
        prev = seen.get(key)
    return prev


def _SharedBest(callback, n_workers):
    # Callback (antes do EarlyStoppingCallback): com vários workers, melhora encontrada por outro processo também zera
    # a contagem de patience deste processo (patience = trials deste worker sem melhora do ESTUDO)
    def cb(study, t):
        if n_workers <= 1: return
        if len(study.directions) > 1:                # mode='multi': menor soma dos objetivos na frente de Pareto
            front = ParetoFront(study)               # = study.best_trials, sem deepcopy de todos os trials (rápido)
            if not front: return
            best = min(front, key=_Score)
        else:
            try: best = study.best_trial
            except ValueError: return                # nenhum trial concluído ainda
        if best.number != t.number and _Score(best) < callback.best_score:
            callback.best_score, callback.best_number = _Score(best), best.number
            callback.best_trial_info = f'Trial #{best.number:03d} (outro worker) | Score: {_Score(best):.4f} | Params: {best.params}'
            callback.trials_without_improvement = 0
    return cb

def OptimizeSeq(
        data=None,
        FileName=None,OptSampler=None,OptSeed=None,OptPrune=False,
        n_study=None,timeout=None,n_trials=None,
        patience=None,
        mS =None,nIS=None,nLS=None,nRS=None,nOS =None,mOS=None,
        N1S=None,N2S=None,N3S=None,τS =None,actS=None,
        feedback='symmetric',wtaG=False,wtaP=False,
        eol=0.3,w=1,wS=None,agg='mean',state='keep',
        OptReset=False,OptWarm=False,n_best=10,
        folder='Optimization',write_table=True,worker=0,n_workers=1,mode='single',cl_kw=None,
        clHS=None,clEtaS=None,model_kw=None,prune_from=0,prune_rul=0.6,prune_hi=0.3):

    '''
        mode: 'single' (padrão) -> um objetivo: agg, sobre os rolamentos, de WAPE_RUL*WAPE_HI de cada rolamento;
              'multi'           -> dois objetivos minimizados separadamente (frente de Pareto):
                                   F_RUL = agg_b(WAPE_RUL_b) e F_HI = agg_b(WAPE_HI_b) (sem normalização).
              Em 'multi': estudos com prefixo mseq<agg>_ (não se misturam com os seq<agg>_ do modo single no mesmo
              banco); sem trial.report/should_prune (o Optuna não os permite com vários objetivos), as podas por
              limiares continuam; patience e melhor trial usam a soma F_RUL + F_HI (o menor valor está na frente).
        Otimização em uma SEQUÊNCIA de um ou mais rolamentos assimilada pelo mesmo modelo (AutoCloud_V5.restart):
            o 1º rolamento é simulado até o EoL; antes de cada rolamento seguinte, teda.restart(ref) zera RUL/HI/WAPE e
            mantém grânulos, RNNs e modelo do erro, e a simulação prossegue (mesmo procedimento da última célula).

        data: lista ordenada de (nome, RS, HI), ex.: [('B1_1', RS11, HI11['PC1']), ('B1_2', RS12, HI12['PC1'])];
              um único rolamento ([('B1_1', RS11, HI11['PC1'])]) = otimização de um rolamento (sem restart).
        agg : 'mean' -> minimiza a média, sobre os rolamentos, de (WAPE_RUL + WAPE_HI) final de cada rolamento;
              'sum'  -> minimiza a soma; 'max' -> minimiza o pior rolamento (V7).
        model_kw: dict(causal, hi_gran, wtaP_train) do AutoCloud_V7 (None: padrões = V6).
        prune_from, prune_rul, prune_hi: com OptPrune, poda por limiares dentro do rolamento (WAPE_RUL > prune_rul ou
              WAPE_HI > prune_hi) a partir do rolamento de índice prune_from da sequência (0 = todos).
        state: estado recorrente das RNNs no início de cada rolamento seguinte (teda.restart):
              'keep' (estado do fim do rolamento anterior), 'reset' (estado inicial) ou 'fixed' (equilíbrio para a
              primeira janela Y[0] do novo rolamento). Pastas: ..._restart_... ('keep') ou ..._restart-<state>_...
        Cada rolamento usa o próprio HI em RefEoL (ref, J, L locais). WAPE_RUL e WAPE_HI de cada rolamento são os valores
        finais (ponderados por (k - k_seg)^2, locais ao rolamento), lidos antes do restart seguinte.
        Faixas de busca [min, max]: mS (m), nIS (nI), nLS (nº de camadas), nRS (neurônios por camada), nOS (nO), mOS (mO),
        N1S, N2S, N3S (expoentes das taxas de aprendizado), τS (τ), actS (ativação), wS (janela w do DSI; None = w fixo).
        Sessões: n_study sessões de n_trials trials (timeout em s, patience em trials sem melhora) para cada nº de camadas;
        OptSampler/OptSeed: sampler e semente base; OptReset apaga os estudos; OptWarm enfileira o melhor das outras
        sessões; n_best: linhas por nº de camadas no Optimization.csv; folder: pasta dos resultados.
        O mesmo w é usado em todos os rolamentos do trial. O rho não entra na otimização (predições pontuais).

        Resultados em <folder>/<FileName>_<B1_1-B1_2>_restart[-<state>]_<feedback>_G<wtaG>P<wtaP>/ (optuna.db e mono/Optimization.csv).
        Optimization.csv: coluna do objetivo (WAPE_mean ou WAPE_sum), os 10 parâmetros (formato de ParseParams),
        w, cl_H, cl_eta e WAPE_RUL_<nome>, WAPE_HI_<nome> de cada rolamento.
        cl_kw: treino em malha fechada fixo, dict(cl_H, cl_eta, cl_every) (None: desligado); clHS / clEtaS: faixas de
              busca [min, max] de cl_H e cl_eta (substituem os valores de cl_kw; cl_eta em passos de 0.005).
        OptPrune: poda ao fim de cada rolamento (trial.report do objetivo parcial) e por limiares dentro do rolamento.
        write_table: False = não grava o Optimization.csv ao fim (execuções em paralelo no mesmo banco: a tabela é
              gerada uma única vez com SeqTable depois que todas terminam). Retorna None nesse caso.
        worker, n_workers: vários processos (workers) otimizando os MESMOS estudos ao mesmo tempo, no mesmo optuna.db
              (worker = 0, ..., n_workers-1; cada processo chama OptimizeSeq com o seu nº e write_table=False).
              O Optuna distribui os trials entre os processos pelo banco. Com n_workers > 1:
                - a semente do sampler inclui o nº do worker (_Seed);
                - o TPE usa constant_liar (_Sampler);
                - combinações concluídas pelos outros workers são relidas do banco antes de simular (_Lookup);
                - melhora encontrada por outro worker zera a contagem de patience deste (_SharedBest).
              n_trials, timeout e patience valem POR worker.
    '''
    if not data: raise ValueError('Informe data com pelo menos um rolamento: [(nome, RS, HI), ...].')
    if agg not in ('mean', 'sum', 'max'): raise ValueError("agg deve ser 'mean', 'sum' ou 'max'.")
    if mode not in ('single', 'multi'): raise ValueError("mode deve ser 'single' ou 'multi'.")
    multi = mode == 'multi'
    if state not in ('keep', 'reset', 'fixed'): raise ValueError("state deve ser 'keep', 'reset' ou 'fixed'.")
    names_b = [str(d[0]) for d in data]
    if len(set(names_b)) != len(names_b): raise ValueError('Nomes de rolamentos repetidos em data.')
    if int(prune_from) < 0: raise ValueError('prune_from deve ser >= 0.')
    model_kw = dict(model_kw or {})
    sigs = []
    for nm, RS_b, HI_b in data:
        s_ = np.asarray(HI_b, dtype=float)
        if s_.ndim > 1 and s_.shape[1] != 1: raise ValueError(f'{nm}: HI deve ter uma única coluna.')
        sigs.append(s_.ravel())
    tag_rs = 'restart' if state == 'keep' else f'restart-{state}'   # 'keep': mesma pasta das versões anteriores
    FileName = f'{FileName}_{"-".join(names_b)}_{tag_rs}_{feedback}_G{int(wtaG)}P{int(wtaP)}'

    if n_study is None: n_study = 1
    if timeout is None: timeout = 60
    if n_trials is None and patience is None: n_trials = 25
    if patience is None:
        if n_trials is None or n_trials < 0.5e4: patience = 500
        else: patience = int(0.02*n_trials)

    if mS  is None: mS  = [1.75,4.25]
    if nIS is None: nIS = [2,40]
    if nLS is None: nLS = [1,5]
    if not 1 <= nLS[0] <= nLS[1]: raise ValueError(f'nLS inválido: requer 1 <= min <= max (recebido {nLS}).')
    if nRS is None: nRS = [1,60]
    if nOS is None: nOS = [1,40]
    if mOS is None: mOS = [0,40]
    if N1S is None: N1S = [1,9]
    if N2S is None: N2S = [1,9]
    if N3S is None: N3S = [1,9]
    if τS  is None: τS  = [1,40]
    if actS is None: actS = [0,1,2]
    wS = _WRange(w, wS)

    # nO limitado para que o fluxo de TODOS os rolamentos alcance o EoL
    for nm, s_ in zip(names_b, sigs):
        if not np.any(s_ <= eol): raise ValueError(f'{nm}: o HI nunca atinge o EoL.')
    nO_max = min(len(s_) - int(np.argmax(s_ <= eol)) for s_ in sigs)
    if nOS[1] > nO_max:
        nOS = [nOS[0], nO_max]
        print(f'nO limitado a {nOS} para que o fluxo de todos os rolamentos alcance o EoL.')
    if nOS[0] > nOS[1]: raise ValueError(f'nOS inválido: o limite para alcançar o EoL é nO <= {nO_max}.')

    obj_name = f'SCORE_{agg}' if multi else f'WAPE_{agg}'
    study_dir = os.path.join(folder, FileName, 'mono')
    os.makedirs(study_dir, exist_ok=True)
    out_path = os.path.join(study_dir, 'Optimization.csv')

    db_path = os.path.abspath(os.path.join(folder, FileName, 'optuna.db'))
    storage = _Storage(db_path)
    # Relógio do processo e tempo acumulado da instância (runtime.json, ao lado do optuna.db).
    # Em paralelo, só o processo principal (worker 0) zera o histórico, para não apagar o tempo dos outros.
    proc_t0 = ProcessStart(os.path.dirname(db_path), reset=OptReset and worker == 0)
    prefix = _SeqPrefix(agg, mode)                 # objetivos 'mean'/'sum' e modos single/multi não se misturam no banco
    summary = []
    nL_cur = None                                   # nº de camadas da rodada atual (laço abaixo)
    seen_cur = {}                                   # combinações já testadas no estudo atual (_Seen; atualizado por _Track)
    Agg = {'mean': lambda v: float(np.mean(v)), 'sum': lambda v: float(np.sum(v)), 'max': lambda v: float(np.max(v))}[agg]
    # Treino em malha fechada (AutoCloud_V6): valores fixos de cl_kw; clHS/clEtaS = faixas de busca de cl_H e cl_eta
    cl0 = dict(cl_H=0, cl_eta=1.0, cl_every=1)
    cl0.update(cl_kw or {})
    if clHS is not None and not 0 <= clHS[0] <= clHS[1]: raise ValueError(f'clHS inválido: {clHS} (requer 0 <= min <= max).')
    if clEtaS is not None and not 0 < clEtaS[0] <= clEtaS[1]:
        raise ValueError(f'clEtaS inválido: {clEtaS} (requer 0 < min <= max).')

    def objective(trial):
        m = trial.suggest_float('m', mS[0], mS[1],step=0.0125)
        nI = trial.suggest_int('nI', nIS[0], nIS[1])
        n_layers = trial.suggest_int('n_layers', nL_cur, nL_cur)   # fixo na rodada (registrado no banco)
        nR = [trial.suggest_int(f'nR_layer_{l}', nRS[0], nRS[1]) for l in range(n_layers)]
        nO = trial.suggest_int('nO', nOS[0], nOS[1])
        N1 = trial.suggest_int('N1', N1S[0], N1S[1])
        N2 = trial.suggest_int('N2', N2S[0], N2S[1])
        N3 = trial.suggest_int('N3', N3S[0], N3S[1])
        τ = trial.suggest_int('τ', τS[0], τS[1])
        act = trial.suggest_int('act', actS[0], actS[1])
        mO = trial.suggest_int('mO', max(1, mOS[0]), min(mOS[1], nI)) 
        w_ = trial.suggest_int('w', wS[0], wS[1])          # janela do DSI (fixa quando wS = None)
        # malha fechada: buscados com clHS/clEtaS ou fixos (cl_kw), sempre registrados no banco (como w)
        cl_H = trial.suggest_int('cl_H', clHS[0], clHS[1]) if clHS is not None else \
            trial.suggest_int('cl_H', int(cl0['cl_H']), int(cl0['cl_H']))
        cl_eta = trial.suggest_float('cl_eta', clEtaS[0], clEtaS[1], step=0.005) if clEtaS is not None else \
            trial.suggest_float('cl_eta', float(cl0['cl_eta']), float(cl0['cl_eta']))
        if mO > nI: raise TrialPruned()
        prev = _Lookup(seen_cur, trial, n_workers)
        if prev is not None: return _Repeat(trial, prev)   # combinação já testada: reutiliza o resultado, sem simular

        # Janelas, EoL e RUL real de cada rolamento (com o próprio HI)
        ds = []
        for (nm, RS_b, HI_b), s_ in zip(data, sigs):
            X, Y, Z, kX = PrepareData(RS_b, HI_b, w_, nI, nO, mO)
            try: ref, J, L = RefEoL(s_, eol, kX, strict=True)
            except ValueError: raise TrialPruned()
            ds.append((nm, X, Y, Z, ref, J, L))

        teda = AutoCloud(m=m,nI=nI,nR=nR,nO=nO,mO=mO,ηS=[N1,N2,N3],act=act,
                         tau=τ,eol=eol,ref=ds[0][4],wtaG=wtaG,wtaP=wtaP,feedback=feedback,
                         cl_H=cl_H,cl_eta=cl_eta,cl_every=int(cl0['cl_every']),**model_kw)
        errs, rs, hs = [], [], []
        for b, (nm, X, Y, Z, ref, J, L) in enumerate(ds):
            if b > 0: teda.restart(ref, state=state, x0=Y[0])   # mantém grânulos, pesos e modelo do erro; zera RUL/HI/WAPE
            for j in range(J):
                teda.run(X[j],Y[j])                             # Y_k: HI na granulação (hi_gran > 0)
                teda.RUL_Prediction(Y[j],mode='single',lim=L)   # WAPE_RUL do passo
                teda.Adapt(Y[j],Z[j])                            # WAPE_HI do passo e treino das RNNs
                if not np.isfinite(teda.hiP[-1]): raise TrialPruned()
                if OptPrune and b >= prune_from and j >= 40 and j%8 == 0:
                    if teda.wape_RUL > prune_rul or teda.wape_HI > prune_hi: raise TrialPruned()
            #if teda.wape_RUL > 0.25 or teda.wape_HI > 0.125: raise TrialPruned()
            wR, wH = float(teda.wape_RUL), float(teda.wape_HI)
            trial.set_user_attr(f'WAPE_RUL_{nm}', wR)
            trial.set_user_attr(f'WAPE_HI_{nm}', wH)
            
            #wR = (wR - 0)/(
            # 0.3 - 0)
            #wH = (wH - 0)/(0.2 - 0) 
            errs.append(wR * wH)
            #errs.append(wR + wH)
            rs.append(wR); hs.append(wH)             # mode='multi': objetivos separados

            if OptPrune and not multi:
                trial.report(Agg(errs), b)           # objetivo parcial ao fim de cada rolamento
                if trial.should_prune(): raise TrialPruned()
        if multi: return Agg(rs), Agg(hs)
        else: return Agg(errs)

    for nL in range(nLS[0], nLS[1] + 1):
        nL_cur = nL
        base_name = f'{prefix}L{nL}-{nL}'
        print(f'\n===== nº de camadas: {nL} ({n_study} sessão(ões) x {n_trials} trials) | {" -> ".join(names_b)} | {obj_name} =====')
        for i in range(n_study):
            study_name = f'{base_name}_s{i+1}'
            print(f'iteration: {i+1} | study: {study_name}')
            if OptReset and study_name in optuna.get_all_study_names(storage):
                optuna.delete_study(study_name=study_name, storage=storage)
                print(f'  {study_name}: estudo anterior apagado (OptReset=True).')

            seed, _ = _Seed(OptSeed, nL, i, study_name, storage, worker)   # depende de n_prev (e do worker)
            if multi:
                study = optuna.create_study(study_name=study_name,storage=storage,load_if_exists=True,
                                            directions=['minimize', 'minimize'],pruner=optuna.pruners.NopPruner(),
                                            sampler=_Sampler(OptSampler,seed,n_workers))
            else:
                study = optuna.create_study(study_name=study_name,storage=storage,load_if_exists=True,direction='minimize',
                                            pruner=optuna.pruners.HyperbandPruner(),sampler=_Sampler(OptSampler,seed,n_workers))
            n_prev, done = len(study.trials), _Complete(study)
            seen_cur.clear(); seen_cur.update(_Seen(study))   # inclui as execuções anteriores (retomada)

            if OptWarm and worker == 0:
                others = [n for n in optuna.get_all_study_names(storage) if n.startswith(base_name + '_s') and n != study_name]
                cand = [t for n in others for t in _Complete(optuna.load_study(study_name=n, storage=storage))]
                if cand:
                    best = min(cand, key=_Score)
                    study.enqueue_trial(best.params, skip_if_exists=True)
                    print(f'  OptWarm: melhor trial das outras sessões enfileirado (score {_Score(best):.4f}).')

            callback = EarlyStoppingCallback(patience=patience, context={
                'nL': [nL, nL], 'session': i+1, 'n_study': n_study, 'study_name': study_name, 'config': FileName,
                'n_prev': n_prev, 'n_trials': n_trials, 'timeout': timeout, 'proc_t0': proc_t0,
                'storage': storage, 'prefix': prefix})
            if done:
                best_prev = min(done, key=_Score)
                callback.best_score = _Score(best_prev)
                callback.best_number = best_prev.number
                callback.best_trial_info = f'Trial #{best_prev.number:03d} (sessões anteriores) | Score: {_Score(best_prev):.4f} | Params: {best_prev.params}'
            print(f'  {study_name}: {n_prev} trials armazenados' + (f', melhor {callback.best_score:.4f}' if done else '')
                  + f' | semente do sampler: {seed}' + (f' | worker {worker + 1}/{n_workers}' if n_workers > 1 else ''))
            study.optimize(objective, n_trials=None if n_trials is None else int(n_trials), timeout=timeout,
                           callbacks=[_Track(seen_cur), _SharedBest(callback, n_workers), callback])

            done = _Complete(study)
            summary.append((study_name, n_prev, len(study.trials), min(_Score(t) for t in done) if done else float('nan')))

    print('\nResumo das sessões (banco: ' + db_path + ')' + (f' | worker {worker + 1}/{n_workers}' if n_workers > 1 else ''))
    for name, n0, n1, best in summary:
        print(f'  {name}: {n0} -> {n1} trials (todos os workers) | melhor {best:.4f}')

    if not write_table:
        print('write_table=False: Optimization.csv não foi atualizado (use SeqTable ao fim de todas as janelas).')
        return None
    return SeqTable(db_path, names_b, agg=agg, n_best=n_best, out_path=out_path, w=w, mode=mode)


def _SeqPrefix(agg, mode='single'):
    # Prefixo dos estudos de OptimizeSeq no banco: seq<agg>_ (single, como antes) ou mseq<agg>_ (multi)
    return f'seq{agg}_' if mode == 'single' else f'mseq{agg}_'


def _SeqRows(db_path, names_b, agg, mode, w):
    # Todos os trials concluídos dos estudos <prefixo de mode/agg> (uma linha por combinação de parâmetros, menor escore
    # primeiro): escore, parâmetros, w, [OBJ_RUL_<agg>, OBJ_HI_<agg> (multi)], WAPE_RUL_<b>, WAPE_HI_<b>, _nL e
    # [pareto (multi)]. None se não houver trial concluído.
    multi = mode == 'multi'
    storage = _Storage(db_path)
    prefix = _SeqPrefix(agg, mode)
    obj_name = f'SCORE_{agg}' if multi else f'WAPE_{agg}'
    obj_cols = [f'OBJ_RUL_{agg}', f'OBJ_HI_{agg}'] if multi else []
    seg_cols = [c for nm in names_b for c in (f'WAPE_RUL_{nm}', f'WAPE_HI_{nm}')]
    rows = []
    for name in optuna.get_all_study_names(storage):
        if not name.startswith(prefix): continue
        for t in _Complete(optuna.load_study(study_name=name, storage=storage)):
            p = t.params
            nR_list = [p[f'nR_layer_{l}'] for l in range(p['n_layers'])]
            prm = [p['m'],p['nI'],str(nR_list),p['nO'],p['mO'],p['N1'],p['N2'],p['N3'],p['τ'],p['act'],p.get('w', w),
                   p.get('cl_H', 0), p.get('cl_eta', 1.0)]   # malha fechada (V6); trials sem os parâmetros: desligada
            # 1ª coluna: multi -> SCORE_<agg> = F_RUL = agg_b(WAPE_RUL_b) (1º objetivo); single -> o objetivo
            rows.append([float(t.values[0]) if multi else _Score(t)] + prm + (list(t.values) if multi else [])
                        + [t.user_attrs.get(c, np.nan) for c in seg_cols] + [p['n_layers']])
    if not rows: return None
    df = pd.DataFrame(rows, columns=[obj_name] + _PRM_NAMES + obj_cols + seg_cols + ['_nL'])
    df = df.sort_values(obj_name).drop_duplicates(subset=_PRM_NAMES).reset_index(drop=True)
    if multi: df['pareto'] = _ParetoMask(df[obj_cols[0]], df[obj_cols[1]]).astype(int)
    return df


_PRM_NAMES = ['m', 'nI', 'nR', 'nO', 'mO', 'N1', 'N2', 'N3', 'TAU', 'activation', 'w', 'cl_H', 'cl_eta']


def SeqTable(db_path, names_b, agg='mean', n_best=10, out_path=None, w=1, mode='single'):
    '''
    Reconstrói o Optimization.csv de OptimizeSeq a partir do banco do Optuna (todos os estudos seq<agg>_*), sem executar
    trials: n_best melhores por nº de camadas, com w e o WAPE de cada rolamento. Usado ao fim de OptimizeSeq e, nas
    execuções em paralelo (uma janela por faixa de nº de camadas, mesmo banco), uma única vez depois que todas terminam.
        db_path : caminho do optuna.db.
        names_b : nomes dos rolamentos, na ordem (ex.: ['B1_1', 'B1_2']).
        out_path: caminho do .csv; None = <pasta do banco>/mono/Optimization.csv.
        w       : valor da coluna w para trials sem o parâmetro 'w' (bancos da V4_7 ou anteriores).
        mode    : 'single' (estudos seq<agg>_) ou 'multi' (estudos mseq<agg>_ de OptimizeSeq(mode='multi')).
    Colunas gravadas: objetivo (WAPE_<agg>; multi: SCORE_<agg> = F_RUL = agg_b(WAPE_RUL_b), média (ou soma) do WAPE_RUL
    final dos rolamentos, o menor valor está na frente de Pareto; a otimização continua minimizando F_RUL e F_HI),
    os parâmetros, w, WAPE_RUL_<b> de todos os rolamentos e depois WAPE_HI_<b> de todos (na ordem da sequência), finais e sem normalização
    (último passo do rolamento enviado ao modelo, no EoL). A 1ª coluna é usada por BestParams/BestParamsW.
    Valores não inteiros gravados com 3 casas decimais (o m arredondado é recuperado por _Parse10).
    Linhas: n_best menores valores da 1ª coluna por nº de camadas; em 'multi', também todos os pontos da frente de
    Pareto (os objetivos e a marcação da frente ficam em ParetoTable, não no .csv).
    '''
    if agg not in ('mean', 'sum', 'max'): raise ValueError("agg deve ser 'mean', 'sum' ou 'max'.")
    if mode not in ('single', 'multi'): raise ValueError("mode deve ser 'single' ou 'multi'.")
    multi = mode == 'multi'
    if not os.path.exists(db_path): raise FileNotFoundError(f'{db_path} não encontrado.')
    if out_path is None:
        os.makedirs(os.path.join(os.path.dirname(db_path), 'mono'), exist_ok=True)
        out_path = os.path.join(os.path.dirname(db_path), 'mono', 'Optimization.csv')
    obj_name = f'SCORE_{agg}' if multi else f'WAPE_{agg}'
    obj_cols = [f'OBJ_RUL_{agg}', f'OBJ_HI_{agg}']
    # WAPE_RUL de todos os rolamentos lado a lado, depois os WAPE_HI (ordem da sequência)
    cols = [obj_name] + _PRM_NAMES + [f'WAPE_RUL_{nm}' for nm in names_b] + [f'WAPE_HI_{nm}' for nm in names_b]

    df_all = _SeqRows(db_path, names_b, agg, mode, w)
    if df_all is None:
        print('Nenhum trial concluído: Optimization.csv não foi gerado.')
        return pd.DataFrame(columns=cols)
    if multi:
        keep = df_all.groupby('_nL', group_keys=False).head(n_best).index.union(df_all.index[df_all['pareto'] == 1])
        df_stdy = df_all.loc[keep]
    else:
        df_stdy = df_all.groupby('_nL', group_keys=False).head(n_best)
    df_stdy = df_stdy.sort_values(['_nL', obj_name], ascending=[True, False])

    print(f'\nOptimization.csv: {n_best} melhores por nº de camadas' + (' + frente de Pareto' if multi else '')
          + f' ({out_path})')
    if multi:
        fr = df_all[df_all['pareto'] == 1].sort_values(obj_cols[0])
        print(f'  frente de Pareto: {len(fr)} pontos não dominados entre {len(df_all)} combinações '
              f'(F_RUL de {fr[obj_cols[0]].min():.4f} a {fr[obj_cols[0]].max():.4f}, '
              f'F_HI de {fr[obj_cols[1]].min():.4f} a {fr[obj_cols[1]].max():.4f})')
    for nL_, grp in df_stdy.groupby('_nL'):
        print(f'  nL={nL_}: {len(grp)} linhas | melhor {grp[obj_name].min():.4f} | pior mantido {grp[obj_name].max():.4f}')

    df_stdy = df_stdy[cols].reset_index(drop=True).round(3)   # valores não inteiros com 3 casas decimais
    df_stdy.to_csv(out_path, index=False, float_format='%.3f')
    return df_stdy


def ParetoTable(db_path, names_b, agg='mean', w=1):
    '''
    mode='multi': todos os trials concluídos dos estudos mseq<agg>_ (uma linha por combinação de parâmetros), com
    SCORE_<agg> (= F_RUL), parâmetros, w, OBJ_RUL_<agg> (F_RUL), OBJ_HI_<agg> (F_HI), WAPE de cada rolamento, nL e pareto
    (1 = não dominado). Ordenada por SCORE (1ª linha = modelo escolhido, menor F_RUL). Não grava arquivo (gráfico da frente).
    '''
    if not os.path.exists(db_path): raise FileNotFoundError(f'{db_path} não encontrado.')
    df = _SeqRows(db_path, names_b, agg, 'multi', w)
    if df is None: return pd.DataFrame()
    return df.rename(columns={'_nL': 'nL'})


def BestParams(csv_path):
    '''Melhor linha (menor erro, 1ª coluna) de um Optimization.csv de OptimizeSeq, no formato de ParseParams:
    [m, nI, nR, nO, mO, N1, N2, N3, τ, act].'''
    dfP = pd.read_csv(csv_path).iloc[:, :11]
    return _Parse10(dfP.sort_values(dfP.columns[0], ascending=True).iloc[0, 1:].values)


def _SnapM(m, step=0.0125, tol=6e-4):
    # O Optimization.csv grava m com 3 casas decimais (ex.: 1.9125 -> 1.912). Os m sugeridos estão na grade do passo
    # (0.0125 em OptimizeSeq; 0.25 em Optimize, múltiplo de 0.0125): o valor a até tol de um ponto da grade volta a esse
    # ponto, para simular o mesmo modelo do trial. Valores fora da grade (ex.: 1.93 digitado) não são alterados.
    m = float(m)
    g = round(round(m / step) * step, 6)
    return g if abs(m - g) <= tol else m


def _Parse10(vals10, w=1):
    # Utils.ParseParams passou a exigir 11 itens [..., act, w]: completa com w e devolve os 10 primeiros
    # (formato [m, nI, nR, nO, mO, N1, N2, N3, τ, act] usado por SimSeq); m volta à grade do passo (_SnapM)
    v = list(vals10)
    v[0] = _SnapM(v[0])
    return ParseParams(v + [w])[:10]


def BestParamsW(csv_path, w=1):
    '''Melhor linha (menor erro, 1ª coluna) de um Optimization.csv de OptimizeSeq: (params, w), com params no
    formato de ParseParams [m, nI, nR, nO, mO, N1, N2, N3, τ, act] e w da coluna 'w' da mesma linha
    (tabelas sem a coluna 'w', da V4_7 ou anteriores: devolve o w informado).'''
    df = pd.read_csv(csv_path)
    row = df.sort_values(df.columns[0], ascending=True).iloc[0]
    params = _Parse10(row.iloc[1:11].values)
    return params, int(row['w']) if 'w' in df.columns else int(w)


def RowParams(src, i=None, cl_every=1, w=1):
    '''
    Parâmetros de uma linha de um Optimization.csv de OptimizeSeq (V4_8 a V6), prontos para simular o mesmo modelo do
    trial: (params, w, cl_kw).
        src     : caminho do Optimization.csv ou o DataFrame lido dele.
        i       : posição da linha (0, 1, ..., como df.iloc[i]); None = melhor linha (menor valor da 1ª coluna).
        params  : [m, nI, nR, nO, mO, N1, N2, N3, τ, act] (formato de ParseParams), com m de volta à grade do passo
                  (_SnapM: a tabela grava m com 3 casas decimais).
        w       : janela do DSI da linha (coluna 'w'; tabelas sem ela: o w informado).
        cl_kw   : dict(cl_H, cl_eta, cl_every) da linha (colunas da V6); tabelas sem as colunas: malha fechada desligada
                  (cl_H = 0). cl_every não está na tabela: use o mesmo valor da otimização.
    '''
    df = pd.read_csv(src) if isinstance(src, (str, os.PathLike)) else src
    if i is None:
        row = df.sort_values(df.columns[0], ascending=True).iloc[0]
    else:
        if not -len(df) <= int(i) < len(df):
            raise IndexError(f'linha {i} fora da tabela ({len(df)} linhas: i = 0 ... {len(df) - 1}).')
        row = df.iloc[int(i)]
    w_ = int(row['w']) if 'w' in df.columns else int(w)
    cl = _RowCL(row, cl_every) or dict(cl_H=0, cl_eta=1.0, cl_every=int(cl_every))
    return _Parse10(row.iloc[1:11].values, w_), w_, cl


def ConfigFromPath(path):
    '''
    Configuração da otimização lida do nome da pasta da instância (OptimizeSeq / TedaOpt_Rn):
    <script>_<instancia>_<B1_1-B1_2>_restart[-<state>]_<feedback>_G<wtaG>P<wtaP>.
    path: pasta da instância ou qualquer arquivo dentro dela (ex.: mono/Optimization.csv).
    Retorna dict(state, feedback, wtaG, wtaP, bearings), para simular com a mesma configuração dos trials.
    V7: rolamentos repetidos no nome (B1_1-B1_1r2: 2ª passagem por B1_1) e, se existir <instância>/config.json
    (TedaOpt_R9), também model_kw = dict(causal, hi_gran, wtaP_train) e cl_every.
    '''
    import re, json
    p = os.path.normpath(os.path.abspath(path))
    parts = p.split(os.sep)
    for k in range(len(parts) - 1, -1, -1):
        m_ = re.search(r'_((?:B\d+_\d+(?:r\d+)?-?)+)_restart(?:-(keep|reset|fixed))?_(symmetric|random)_G([01])P([01])$',
                       parts[k])
        if m_:
            cfg = dict(state=m_.group(2) or 'keep', feedback=m_.group(3), wtaG=m_.group(4) == '1',
                       wtaP=m_.group(5) == '1', bearings=m_.group(1).split('-'))
            js = os.path.join(os.sep.join(parts[:k + 1]), 'config.json')
            if os.path.exists(js):
                with open(js, encoding='utf-8') as f: extra = json.load(f)
                cfg['model_kw'] = extra.get('model_kw', {})
                cfg['cl_every'] = int(extra.get('cl_every', 1))
            else:
                cfg['model_kw'], cfg['cl_every'] = {}, 1
            return cfg
    raise ValueError(f'{path}: nenhuma pasta no formato <...>_restart[-<state>]_<feedback>_G<0|1>P<0|1>.')


def _RowCL(row, cl_every=1):
    # cl_kw de uma linha do Optimization.csv (colunas cl_H e cl_eta da V6); None se a tabela não tem as colunas
    if 'cl_H' not in row.index or 'cl_eta' not in row.index: return None
    return dict(cl_H=int(row['cl_H']), cl_eta=float(row['cl_eta']), cl_every=int(cl_every))


def BestParamsCL(csv_path, w=1, cl_every=1):
    '''Como BestParamsW, mais o treino em malha fechada da mesma linha: (params, w, cl_kw), com
    cl_kw = dict(cl_H, cl_eta, cl_every) pronto para SimSeq(..., cl_kw=cl_kw) ou AutoCloud(..., **cl_kw).
    cl_every não está na tabela (não é otimizado): use o mesmo valor da otimização. Tabelas sem as colunas cl_H/cl_eta
    (V5 ou anteriores): cl_kw = None (sem malha fechada).'''
    df = pd.read_csv(csv_path)
    row = df.sort_values(df.columns[0], ascending=True).iloc[0]
    return _Parse10(row.iloc[1:11].values), (int(row['w']) if 'w' in df.columns else int(w)), _RowCL(row, cl_every)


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


# =====================================================================================================================
# Otimização do rho (separada da otimização do modelo)
# =====================================================================================================================
_RHO_MODES = ('static', 'grid', 'grad', 'conformal')
_RHO_PRM = {'static': [], 'grid': ['rho_lam'], 'grad': ['rho_eta', 'rho_T', 'rho_beta'],
            'conformal': ['rho_kappa', 'rho_alpha']}
_RHO_COLS = ['rho', 'rho_lam', 'rho_eta', 'rho_T', 'rho_beta', 'rho_kappa', 'rho_alpha']


def _RhoParams(csv_path, row, params, w):
    # Parâmetros do modelo: diretamente (params, w) ou de uma linha do Optimization.csv de OptimizeSeq;
    # 3º valor: cl_kw da linha (colunas cl_H/cl_eta da V6) ou None
    if params is not None:
        if w is None: raise ValueError('Informe w junto com params.')
        return list(params), int(w), None
    if csv_path is None: raise ValueError('Informe csv_path (Optimization.csv de OptimizeSeq) ou params e w.')
    if row is None: return BestParamsCL(csv_path)
    df = pd.read_csv(csv_path)
    r = df.loc[row] if row in df.index else df.iloc[int(row)]
    return _Parse10(r.iloc[1:11].values), (int(r['w']) if 'w' in df.columns else 1), _RowCL(r)


def _RhoPid(params, w, names_b, state, eol, feedback, wtaG, wtaP, cl_kw=None, model_kw=None):
    # Identificador curto do modelo (parâmetros e configuração): os estudos do rho de modelos diferentes não se misturam
    import hashlib
    key = repr(([float(params[0])] + [p if isinstance(p, list) else int(p) for p in params[1:]], int(w), list(names_b),
                state, float(eol), feedback, bool(wtaG), bool(wtaP))
               + ((sorted(cl_kw.items()),) if cl_kw else ())      # sem cl_kw: mesmo identificador da V5
               + ((sorted(model_kw.items()),) if model_kw else ()))   # sem model_kw: mesmo identificador da V6
    return hashlib.sha1(key.encode('utf8')).hexdigest()[:8]


def _RhoBase(params, data, w, state, eol, feedback, wtaG, wtaP, cl_kw=None, model_kw=None):
    # Simulação única do modelo (predições pontuais): por rolamento, h previsto, h real, erro real |e_k| e erro estimado
    # e_k = |RLS| que forma o intervalo do passo. Nada disso depende do rho (AutoCloud_V5).
    base = []
    def on_end(t, nm, i):
        base.append(dict(nome=nm, hiP=t.hiP.copy(), hiR=t.hiR.copy(), e=t.eR.copy(), ehat=np.abs(t.eP).copy()))
    SimSeq(params, data, state=state, mode_rul='single', eol=eol, w=w, feedback=feedback, wtaG=wtaG, wtaP=wtaP,
           store=False, on_end=on_end, cl_kw=cl_kw, model_kw=model_kw)
    return base


def RhoReplay(base, rho, rho_kw):
    '''
    Repete a atualização online do rho do AutoCloud_V5 (UpdateRho, mesma ordem de UpdateRLS) sobre as séries gravadas
    por _RhoBase, sem simular o modelo: rho de cada passo, intervalo do HI [hiP -/+ rho_k*e_k] e qualidade por rolamento.
    O rho e o estado da atualização continuam de um rolamento para o seguinte (como em AutoCloud.restart).
    Retorna uma lista (um dict por rolamento): rho_hist, hiL, hiU, cov, sp, V (média(cov)*média(sp)), V_step (média(cov*sp)).
    '''
    ac = AutoCloud(m=1.0, rho=rho, **rho_kw)                 # só o estado do rho é usado
    out = []
    for b in base:
        n = len(b['e'])
        rh = np.empty(n)
        for k in range(n):
            rh[k] = ac.rho
            ac.UpdateRho(b['e'][k], b['ehat'][k])
        half = rh * b['ehat']
        hiL, hiU = b['hiP'] - half, b['hiP'] + half
        cov = ((b['hiR'] >= hiL) & (b['hiR'] <= hiU)).astype(float)
        sp = np.maximum(0.0, 1.0 - (hiU - hiL) / ac.sp_range)
        out.append(dict(nome=b['nome'], rho_hist=rh, hiL=hiL, hiU=hiU, cov=float(cov.mean()), sp=float(sp.mean()),
                        V=float(cov.mean() * sp.mean()), V_step=float((cov * sp).mean())))
    return out


def _RhoBaseW(params, data, w, state, eol, feedback, wtaG, wtaP, cl_kw, model_kw, protocol, fixed):
    # Protocolos 1/2: simulação única do modelo (predições pontuais) gravando, a cada passo, os limites L(ε) e U(ε)
    # do HI um passo à frente na grade E = geomspace(rho_min, rho_max, rho_n) (AutoCloud_V8.WeightGranule, pesos do
    # passo k). Os limites não dependem do rho (o rho não altera predições nem treino).
    base = []
    def on_end(t, nm, i):
        L, U = np.array(t.wbL_hist, float), np.array(t.wbU_hist, float)
        n = min(len(t.hiR), len(L))
        base.append(dict(nome=nm, hiP=t.hiP[:n].copy(), hiR=t.hiR[:n].copy(), L=L[:n], U=U[:n], E=t.rho_eval.copy()))
    rk = dict(rho_mode='static', rho_protocol=int(protocol), wb_store=True, **fixed)
    SimSeq(params, data, state=state, mode_rul='single', rho=fixed['rho_min'], eol=eol, w=w, feedback=feedback,
           wtaG=wtaG, wtaP=wtaP, store=False, on_end=on_end, rho_kw=rk, cl_kw=cl_kw, model_kw=model_kw)
    return base


def _BoundsAt(L, U, hP, E, rho):
    # Limites do HI no rho a partir da grade E (interpolação linear em log ε entre os pontos da grade; abaixo de E[0],
    # linear entre ε = 0, onde o intervalo é degenerado em hP, e E[0]). Exato nos pontos da grade.
    if rho >= E[-1]: return float(L[-1]), float(U[-1])
    if rho <= E[0]:
        f = rho / E[0]
        return float(hP + f * (L[0] - hP)), float(hP + f * (U[0] - hP))
    lE = np.log(E)
    return float(np.interp(np.log(rho), lE, L)), float(np.interp(np.log(rho), lE, U))


def RhoReplayW(base, rho, rho_kw, protocol):
    '''
    Protocolos 1/2: repete a atualização online do rho (= ε dos pesos; AutoCloud_V8.UpdateRhoW, mesma ordem de
    UpdateRLS) sobre os limites L(ε)/U(ε) gravados por _RhoBaseW, sem simular o modelo. Intervalo do HI de cada passo:
    limites no rho do passo (_BoundsAt: exatos na grade, interpolados entre os pontos). rho_kw deve ter os mesmos
    rho_min, rho_max e rho_n da simulação gravada (mesma grade). O rho e o estado da atualização continuam de um
    rolamento para o seguinte. Retorna, por rolamento: rho_hist, hiL, hiU, cov, sp, V (média(cov)*média(sp)), V_step.
    '''
    ac = AutoCloud(m=1.0, rho=rho, rho_protocol=int(protocol), **rho_kw)     # só o estado do rho é usado
    out = []
    for b in base:
        E = b['E']
        if len(E) != len(ac.rho_eval) or not np.allclose(E, ac.rho_eval):
            raise ValueError('RhoReplayW: rho_min/rho_max/rho_n diferentes dos da simulação gravada.')
        n = len(b['hiR'])
        rh, hiL, hiU = np.empty(n), np.full(n, np.nan), np.full(n, np.nan)
        for k in range(n):
            rh[k] = ac.rho
            L, U = b['L'][k], b['U'][k]
            if np.all(np.isfinite(L)):
                hiL[k], hiU[k] = _BoundsAt(L, U, b['hiP'][k], E, ac.rho)
                ac._wb = (L, U, hiL[k], hiU[k])
            else:
                ac._wb = None
            ac.UpdateRhoW(b['hiR'][k])
        ok = np.isfinite(hiL)
        cov = ((b['hiR'][ok] >= hiL[ok]) & (b['hiR'][ok] <= hiU[ok])).astype(float)
        sp = np.maximum(0.0, 1.0 - (hiU[ok] - hiL[ok]) / ac.sp_range)
        out.append(dict(nome=b['nome'], rho_hist=rh, hiL=hiL, hiU=hiU, cov=float(cov.mean()), sp=float(sp.mean()),
                        V=float(cov.mean() * sp.mean()), V_step=float((cov * sp).mean())))
    return out


def _RhoTag(Vtarget, protocol):
    # Alvo nos nomes dos estudos e do csv: protocolo 3 mantém os nomes anteriores (rho_HI_..., Optimization.csv)
    return Vtarget if int(protocol) == 3 else f'{Vtarget}P{int(protocol)}'


def _RulQuality(t):
    # Qualidade do intervalo da RUL de um rolamento (oráculo: usa a RUL real): cobertura, especificidade com
    # Range = amplitude da RUL real do rolamento, V = média(cov)*média(sp)
    rR, rL, rU = np.asarray(t.rulR, float), np.asarray(t.rulL, float), np.asarray(t.rulU, float)
    Range = max(float(rR.max() - rR.min()), 1.0)
    cov = ((rR >= rL) & (rR <= rU)).astype(float)
    sp = np.maximum(0.0, 1.0 - (rU - rL) / Range)
    return dict(cov=float(cov.mean()), sp=float(sp.mean()), V=float(cov.mean() * sp.mean()),
                V_step=float((cov * sp).mean()), rho_hist=np.asarray(t.rho_hist, float).copy())


def OptimizeRho(
        data=None, csv_path=None, row=None, params=None, w=None, folder=None,
        Vtarget='HI', rho_modes=('grid',), agg='mean',
        state='keep', eol=0.3, feedback='symmetric', wtaG=False, wtaP=False, intr_state='carry',
        rhoS=None, lamS=None, etaS=None, TS=None, betaS=None, kappaS=None, alphaS=None,
        rho_min=None, rho_max=None, rho_n=50, sp_range=1.0,
        OptSampler='tpe', OptSeed=1, n_study=1, n_trials=500, patience=200, timeout=3600,
        OptReset=False, n_best=10, cl_kw=None, model_kw=None, rho_protocol=3):
    '''
    Otimiza os parâmetros do rho (AutoCloud_V5) com o modelo FIXO, encontrado antes por OptimizeSeq.
    Maximiza V = média(cov)*média(sp) do intervalo (Princípio da Granularidade Justificável), agregado sobre os
    rolamentos (agg: 'mean' ou 'sum'); o Optuna minimiza 1 - V (mean) ou -V (sum).

    Modelo:
        csv_path: Optimization.csv de OptimizeSeq (<instância>/mono/Optimization.csv); row: índice (rótulo do DataFrame)
                  ou posição da linha; None = melhor linha (BestParamsW). Ou params = [m, nI, nR, nO, mO, N1, N2, N3, τ, act]
                  e w diretamente, com folder = pasta da instância.
        data, state, eol, feedback, wtaG, wtaP: os mesmos de OptimizeSeq (sequência de rolamentos e restart).
    Vtarget:
        'HI' : intervalo do HI um passo à frente (causal: o valor real é conhecido no passo seguinte). O modelo é simulado
               UMA vez (predições pontuais; o rho não altera predições, treino das RNNs nem o modelo RLS do erro) e cada
               trial apenas repete a atualização do rho sobre as séries gravadas (RhoReplay): milissegundos por trial.
               Especificidade com Range = sp_range (1 = faixa do HI).
        'RUL': intervalo da RUL (RULInterv, com intr_state): ORÁCULO, usa a RUL real (EoL conhecido só ao fim da vida),
               apenas para análise; cada trial simula toda a sequência com RUL intervalar (lento).
    rho_modes: modos de AutoCloud_V5 otimizados, um estudo por modo ('static', 'grid', 'grad', 'conformal').
        Faixas de busca [min, max] (log: escala logarítmica):
            rhoS   : rho estático ou inicial (log; padrão [rho_min, rho_max])
            lamS   : 'grid', fator de esquecimento rho_lam (padrão [0.8, 1.0])
            etaS, TS, betaS: 'grad', rho_eta (log, [1e-3, 1]), rho_T (log, [0.05, 2]), rho_beta ([0, 0.95])
            kappaS, alphaS : 'conformal', rho_kappa (log, [1e-3, 0.5]), rho_alpha ([0.01, 0.5])
        Fixos: rho_min, rho_max (limites do rho nos modos dinâmicos), rho_n (grade de 'grid'), sp_range.
        Padrões: protocolo 3 -> rho_min = 1e-3, rho_max = 10; protocolos 1/2 -> rho_min = 1e-5, rho_max = 1.
    rho_protocol: protocolo de granularidade do rho (AutoCloud_V8):
        3 (padrão): grânulo na saída, [x_pred -/+ rho*e]; Vtarget='HI' repete UpdateRho (RhoReplay). Como antes.
        1, 2      : grânulo nos pesos (eq. 4 / eq. 5), rho = ε dos pesos (protocolo 1: rho_max <= 1).
                    Vtarget='HI': UMA simulação grava os limites L(ε)/U(ε) do HI na grade
                    geomspace(rho_min, rho_max, rho_n) e cada trial repete UpdateRhoW (RhoReplayW): o intervalo
                    do rho do passo é exato nos pontos da grade e interpolado (log ε) entre eles. 'grid' usa
                    só pontos da grade (exato); 'static', 'grad' e 'conformal' interpolam.
                    Vtarget='RUL': cada trial simula a sequência com o protocolo (lento; oráculo).
        Estudos rho_<Vtarget>P<p>_..., resultado rho/Optimization_P<p>.csv (RUL: Optimization_RULP<p>.csv);
        o protocolo 3 mantém os nomes anteriores. rho_protocol também pode vir em model_kw (mesmo valor).
        Use o resultado (BestRho) com o MESMO protocolo: o rho de um protocolo não tem sentido nos outros.
    Sessões: n_study sessões de n_trials trials por modo; patience (trials sem melhora), timeout (s), OptSampler, OptSeed,
        OptReset (apaga os estudos do rho deste modelo e alvo).
    Banco: <instância>/optuna.db (mesmo de OptimizeSeq), estudos rho_<Vtarget>_<agg>_<modo>_<pid>_s<i>, com pid = id do
        modelo (parâmetros, w, rolamentos e configuração): modelos diferentes não se misturam.
    Resultado: <instância>/rho/Optimization.csv (Vtarget='HI') ou rho/Optimization_RUL.csv (Vtarget='RUL'), RhoTable:
        n_best maiores V de cada modo já otimizado para este modelo (todos os estudos do banco, não só os desta chamada),
        com os parâmetros do rho, V, cov, sp e rho final de cada rolamento, e os parâmetros do modelo. Retorna o DataFrame.
        BestRho lê a melhor linha.
    '''
    if not data: raise ValueError('Informe data com pelo menos um rolamento: [(nome, RS, HI), ...].')
    if Vtarget not in ('HI', 'RUL'): raise ValueError("Vtarget deve ser 'HI' ou 'RUL'.")
    # protocolo: argumento ou model_kw (fora do model_kw daqui em diante: não entra no id do modelo nem é repassado)
    model_kw = dict(model_kw or {})
    if 'rho_protocol' in model_kw:
        pk = int(model_kw.pop('rho_protocol'))
        if rho_protocol != 3 and pk != int(rho_protocol):
            raise ValueError(f'rho_protocol={rho_protocol} diferente do model_kw (rho_protocol={pk}).')
        rho_protocol = pk
    model_kw = model_kw or None
    rho_protocol = int(rho_protocol)
    if rho_protocol not in (1, 2, 3): raise ValueError('rho_protocol deve ser 1, 2 ou 3.')
    if rho_min is None: rho_min = 1e-3 if rho_protocol == 3 else 1e-5
    if rho_max is None: rho_max = 10.0 if rho_protocol == 3 else 1.0
    if rho_protocol == 1: rho_max = min(float(rho_max), 1.0)          # eq. 4: ε ∈ [0, 1]
    if not 0 < rho_min < rho_max: raise ValueError(f'requer 0 < rho_min < rho_max (recebido {rho_min}, {rho_max}).')
    vtag = _RhoTag(Vtarget, rho_protocol)
    if agg not in ('mean', 'sum'): raise ValueError("agg deve ser 'mean' ou 'sum'.")
    rho_modes = [rho_modes] if isinstance(rho_modes, str) else list(rho_modes)
    bad = [m_ for m_ in rho_modes if m_ not in _RHO_MODES]
    if bad: raise ValueError(f'rho_modes inválidos: {bad} (use {_RHO_MODES}).')
    rhoS = rhoS or [rho_min, rho_max]
    lamS, etaS, TS, betaS = lamS or [0.8, 1.0], etaS or [1e-3, 1.0], TS or [0.05, 2.0], betaS or [0.0, 0.95]
    kappaS, alphaS = kappaS or [1e-3, 0.5], alphaS or [0.01, 0.5]
    if not 0 < rhoS[0] <= rhoS[1]: raise ValueError(f'rhoS inválido: {rhoS} (requer 0 < min <= max).')

    params, w, cl_row = _RhoParams(csv_path, row, params, w)
    if cl_kw is None: cl_kw = cl_row        # malha fechada da linha escolhida do Optimization.csv (V6)
    names_b = [str(d[0]) for d in data]
    if folder is None:
        if csv_path is None: raise ValueError('Informe folder (pasta da instância) quando params é passado diretamente.')
        folder = os.path.dirname(os.path.dirname(os.path.abspath(csv_path)))     # <instância>/mono/Optimization.csv
    os.makedirs(os.path.join(folder, 'rho'), exist_ok=True)
    db_path = os.path.abspath(os.path.join(folder, 'optuna.db'))
    storage = _Storage(db_path)
    pid = _RhoPid(params, w, names_b, state, eol, feedback, wtaG, wtaP, cl_kw, model_kw)
    fixed = dict(rho_min=float(rho_min), rho_max=float(rho_max), rho_n=int(rho_n), sp_range=float(sp_range))
    Agg = (lambda v: float(np.mean(v))) if agg == 'mean' else (lambda v: float(np.sum(v)))
    print(f'OptimizeRho | Vtarget={Vtarget} | rho_protocol={rho_protocol} | modos={rho_modes} | modelo {pid}: params={params} w={w} | '
          f'{" -> ".join(names_b)} | banco {db_path}')
    if Vtarget == 'RUL':
        print('  Aviso: Vtarget=RUL usa a RUL real (oráculo, apenas análise) e simula a sequência inteira a cada trial.')
        base = None
    else:
        t0 = time.time()
        if rho_protocol == 3:
            base = _RhoBase(params, data, w, state, eol, feedback, wtaG, wtaP, cl_kw, model_kw)
        else:
            base = _RhoBaseW(params, data, w, state, eol, feedback, wtaG, wtaP, cl_kw, model_kw, rho_protocol, fixed)
        print(f'  simulação do modelo (uma vez): {time.time() - t0:.1f} s | passos por rolamento: '
              f'{[len(b["hiR"]) for b in base]}')

    def suggest(trial, mode):
        rho = trial.suggest_float('rho', rhoS[0], rhoS[1], log=True)
        kw = dict(rho_mode=mode, **fixed)
        if mode == 'grid':
            kw['rho_lam'] = trial.suggest_float('rho_lam', lamS[0], lamS[1])
        elif mode == 'grad':
            kw['rho_eta'] = trial.suggest_float('rho_eta', etaS[0], etaS[1], log=True)
            kw['rho_T'] = trial.suggest_float('rho_T', TS[0], TS[1], log=True)
            kw['rho_beta'] = trial.suggest_float('rho_beta', betaS[0], betaS[1])
        elif mode == 'conformal':
            kw['rho_kappa'] = trial.suggest_float('rho_kappa', kappaS[0], kappaS[1], log=True)
            kw['rho_alpha'] = trial.suggest_float('rho_alpha', alphaS[0], alphaS[1])
        return rho, kw

    def evaluate(rho, kw):
        if Vtarget == 'HI':
            return RhoReplay(base, rho, kw) if rho_protocol == 3 else RhoReplayW(base, rho, kw, rho_protocol)
        if rho_protocol != 3: kw = dict(kw, rho_protocol=rho_protocol)
        res = []
        def on_end(t, nm, i): res.append(dict(nome=nm, **_RulQuality(t)))
        SimSeq(params, data, state=state, mode_rul='interval', rho=rho, intr_state=intr_state, eol=eol, w=w,
               feedback=feedback, wtaG=wtaG, wtaP=wtaP, store=False, on_end=on_end, rho_kw=kw, cl_kw=cl_kw,
               model_kw=model_kw)
        return res

    summary = []
    for mi, mode in enumerate(rho_modes):
        base_name = f'rho_{vtag}_{agg}_{mode}_{pid}'
        def objective(trial, mode=mode):
            rho, kw = suggest(trial, mode)
            res = evaluate(rho, kw)
            for r in res:
                for k in ('V', 'cov', 'sp', 'V_step'): trial.set_user_attr(f'{k}_{r["nome"]}', r[k])
                trial.set_user_attr(f'rho_fim_{r["nome"]}', float(r['rho_hist'][-1]) if len(r['rho_hist']) else float('nan'))
            V = Agg([r['V'] for r in res])
            trial.set_user_attr('V', V)
            return 1.0 - V if agg == 'mean' else -V
        print(f'\n===== rho_mode: {mode} ({n_study} sessão(ões) x {n_trials} trials) | Vtarget={Vtarget} | '
              f'rho_protocol={rho_protocol} =====')
        for i in range(n_study):
            study_name = f'{base_name}_s{i + 1}'
            if OptReset and study_name in optuna.get_all_study_names(storage):
                optuna.delete_study(study_name=study_name, storage=storage)
                print(f'  {study_name}: estudo anterior apagado (OptReset=True).')
            seed, _ = _Seed(OptSeed, mi, i, study_name, storage)
            study = optuna.create_study(study_name=study_name, storage=storage, load_if_exists=True, direction='minimize',
                                        sampler=_Sampler(OptSampler, seed))
            n_prev, done = len(study.trials), _Complete(study)
            callback = EarlyStoppingCallback(patience=patience, context={
                'nL': mode, 'session': i + 1, 'n_study': n_study, 'study_name': study_name, 'config': f'rho {pid}',
                'n_prev': n_prev, 'n_trials': n_trials, 'timeout': timeout})
            if done:
                best_prev = min(done, key=lambda t: t.value)
                callback.best_score, callback.best_number = best_prev.value, best_prev.number
                callback.best_trial_info = (f'Trial #{best_prev.number:03d} (sessões anteriores) | V: '
                                            f'{best_prev.user_attrs.get("V", float("nan")):.4f} | Params: {best_prev.params}')
            study.optimize(objective, n_trials=None if n_trials is None else int(n_trials), timeout=timeout,
                           callbacks=[callback])
            done = _Complete(study)
            summary.append((study_name, n_prev, len(study.trials),
                            max(t.user_attrs.get('V', float('nan')) for t in done) if done else float('nan')))

    print('\nResumo das sessões do rho (banco: ' + db_path + ')')
    for name, n0, n1, best in summary:
        print(f'  {name}: {n0} -> {n1} trials , melhor V {best:.4f}')
    return RhoTable(db_path, names_b, params, w, Vtarget=Vtarget, agg=agg, rho_modes=_RHO_MODES, n_best=n_best,
                    state=state, eol=eol, feedback=feedback, wtaG=wtaG, wtaP=wtaP, fixed=fixed, cl_kw=cl_kw,
                    model_kw=model_kw, rho_protocol=rho_protocol)


def RhoTable(db_path, names_b, params, w, Vtarget='HI', agg='mean', rho_modes=_RHO_MODES, n_best=10, out_path=None,
             state='keep', eol=0.3, feedback='symmetric', wtaG=False, wtaP=False, fixed=None, cl_kw=None,
             model_kw=None, rho_protocol=3):
    '''
    Reconstrói <instância>/rho/Optimization.csv (Vtarget='HI'; 'RUL': rho/Optimization_RUL.csv) a partir do banco
    (estudos do rho do modelo params/w e do alvo Vtarget):
    n_best maiores V por modo. Colunas: V_<agg>, rho_mode, rho, rho_lam, rho_eta, rho_T, rho_beta, rho_kappa, rho_alpha
    (vazias quando o modo não as usa), rho_min, rho_max, rho_n, sp_range, por rolamento V_<b>, cov_<b>, sp_<b>,
    rho_fim_<b> e, ao fim, Vtarget, os parâmetros do modelo (params), w e rho_protocol.
    rho_protocol 1/2: estudos rho_<Vtarget>P<p>_... e arquivo rho/Optimization_P<p>.csv (RUL: Optimization_RULP<p>.csv).
    '''
    storage = _Storage(db_path)
    model_kw = {k: v for k, v in (model_kw or {}).items() if k != 'rho_protocol'} or None
    pid = _RhoPid(params, w, names_b, state, eol, feedback, wtaG, wtaP, cl_kw, model_kw)
    rho_protocol = int(rho_protocol)
    if fixed is None:
        fixed = dict(rho_min=1e-3, rho_max=10.0, rho_n=50, sp_range=1.0) if rho_protocol == 3 else \
                dict(rho_min=1e-5, rho_max=1.0, rho_n=50, sp_range=1.0)
    vtag = _RhoTag(Vtarget, rho_protocol)
    if out_path is None:
        out_path = os.path.join(os.path.dirname(db_path), 'rho', 'Optimization.csv' if vtag == 'HI' else f'Optimization_{vtag}.csv')
        if vtag.startswith('HIP'): out_path = os.path.join(os.path.dirname(db_path), 'rho', f'Optimization_P{rho_protocol}.csv')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    seg = [c for nm in names_b for c in (f'V_{nm}', f'cov_{nm}', f'sp_{nm}', f'rho_fim_{nm}')]
    cols = [f'V_{agg}', 'rho_mode'] + _RHO_COLS + list(fixed) + seg + ['Vtarget', 'params', 'w', 'rho_protocol']
    rows = []
    for mode in rho_modes:
        prefix = f'rho_{vtag}_{agg}_{mode}_{pid}_s'
        for name in optuna.get_all_study_names(storage):
            if not name.startswith(prefix): continue
            for t in _Complete(optuna.load_study(study_name=name, storage=storage)):
                rows.append([t.user_attrs.get('V', np.nan), mode] + [t.params.get(c, np.nan) for c in _RHO_COLS]
                            + list(fixed.values()) + [t.user_attrs.get(c, np.nan) for c in seg]
                            + [Vtarget, str(list(params)), int(w), rho_protocol])
    if not rows:
        print(f'Nenhum trial do rho concluído: {os.path.basename(out_path)} não foi gerado.')
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows, columns=cols).sort_values(f'V_{agg}', ascending=False)
    df = df.drop_duplicates(subset=['rho_mode'] + _RHO_COLS).groupby('rho_mode', group_keys=False).head(n_best)
    df = df.sort_values(f'V_{agg}', ascending=False).reset_index(drop=True)
    df.to_csv(out_path, index=False)
    print(f'\n{os.path.basename(out_path)} (rho_protocol={rho_protocol}): {n_best} maiores V por modo ({out_path})')
    for mode, g in df.groupby('rho_mode', sort=False):
        print(f'  {mode}: melhor V {g[f"V_{agg}"].max():.4f} | ' + ' | '.join(
            f'{c}={g.iloc[0][c]:.4g}' for c in ['rho'] + _RHO_PRM[mode]))
    return df


def BestRho(csv_path, mode=None):
    '''
    Melhor linha (maior V, 1ª coluna) do rho/Optimization.csv de OptimizeRho; mode = None (todos os modos) ou um modo.
    Retorna (rho, rho_kw), prontos para SimSeq(..., rho=rho, rho_kw=rho_kw) ou AutoCloud(..., rho=rho, **rho_kw).
    rho_kw NÃO inclui rho_protocol (passe-o à parte); o protocolo da tabela é impresso e deve ser o mesmo da
    simulação (rho/Optimization.csv: 3; rho/Optimization_P<p>.csv: p).
    '''
    df = pd.read_csv(csv_path)
    if mode is not None:
        df = df[df['rho_mode'] == mode]
        if df.empty: raise ValueError(f'Nenhuma linha com rho_mode={mode} em {csv_path}.')
    r = df.sort_values(df.columns[0], ascending=False).iloc[0]
    kw = dict(rho_mode=r['rho_mode'], rho_min=float(r['rho_min']), rho_max=float(r['rho_max']),
              rho_n=int(r['rho_n']), sp_range=float(r['sp_range']))
    kw.update({c: float(r[c]) for c in _RHO_PRM[r['rho_mode']]})
    p = int(r['rho_protocol']) if 'rho_protocol' in r.index and pd.notna(r['rho_protocol']) else 3
    print(f'BestRho: {os.path.basename(csv_path)} | rho_protocol={p} | rho={float(r["rho"]):.4g} | {kw}')
    return float(r['rho']), kw
