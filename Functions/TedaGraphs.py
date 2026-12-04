import numpy as np
import matplotlib.pyplot as plt
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import plotly.express as px
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.gridspec as gridspec
import matplotlib as mpl

def cm(x):
    return x/2.54

def plot_RUL_CI(teda, startX=None, startY=None, endX=None, endY=None,
                anchor=None, w=5.5, h=2, out=None, name='Name', lw1=1.5,
                lw2=1, mk1=3, mk2=6, ftcks=7, flbl=8.5, fttl=8, flgnd=7,
                loc=None, rect=[0, 0, 1, 1], ncol=1, tol=25):

    rulR = teda.rulR
    rulP = teda.rulP
    rulL = teda.rulL
    rulU = teda.rulU
    x = teda.cycleP

    eolX = teda.eolX
    eolY = rulP[np.where(x==eolX)[0][0]]
    end = np.where(x==eolX)[0][0] +1

    cmap = mpl.colormaps.get_cmap('tab20').resampled(len(teda.c))
    colors = [cmap(i) for i in range(len(teda.c))]

    fig, ax = plt.subplots(figsize=(w, h))

    ax.fill_between(x[:end], (1 - tol / 100) * rulR[:end], (1 + tol / 100) * rulR[:end],
                    color='gray', alpha=0.25, label=f"T-{tol}%", linewidth=lw1)
    ax.fill_between(x[:end], rulU[:end], rulL[:end],
                    color='skyblue', alpha=0.25, label=f"Uncertainty", linewidth=lw1)
    ax.plot([eolX, eolX], [-10, np.max(teda.rulU) * 1.2], color='black', linestyle='--', linewidth=lw2)
    ax.plot([x[0], x[-1]], [eolY,eolY], color='black', linestyle='--', linewidth=lw2)
    
    ax.plot(x[:end], rulR[:end], linestyle='-', linewidth=lw1, color='black', label="R-RUL")
    ax.plot(x[:end], rulP[:end], linestyle='-', linewidth=lw1, color='blue', label="P-RUL")
    ax.plot(x[:end], rulU[:end], linestyle='-', linewidth=lw2, color='blue')
    ax.plot(x[:end], rulL[:end], linestyle='-', linewidth=lw2, color='blue')


    for i,cloud in enumerate(teda.c):
        gx, gy = np.array(cloud.t)+getattr(teda, 'st', 0)-1, cloud.rul
        ax.plot(gx, gy, marker='o', color=colors[i], markersize=mk1,
            linestyle='', label=f'G{cloud.ID}')
    ax.plot(eolX, eolY, marker='x', color='black', markersize=mk2, linestyle='', markeredgewidth=mk2/3, label='EoL')
    ax.set_xlim(startX, endX)
    ax.set_ylim(startY, endY)
    ax.set_xlabel("Cycle", fontsize=flbl)
    ax.set_ylabel("RUL/Cycle", fontsize=flbl)
    ax.set_title(f'{name} - Granular RUL Prediction', fontsize=fttl)
    ax.tick_params(axis='both', labelsize=ftcks, colors='black')
    ax.grid(True, linewidth=0.5)

    ax.legend(fontsize=flgnd, framealpha=0.85, loc=loc, bbox_to_anchor=anchor, ncol=ncol, columnspacing=0.7)

    fig.tight_layout(rect=rect)

    # Salvar
    if out is not None:
        fig.savefig(out, dpi=500, transparent=False)

    plt.show()

def plot_HI(teda,w=6,h=4,rect =[0,0,1,1],out=None,name=None,lnwdth=0.75,ftcks=7, flbl=8, fttl=8.5, 
            flgnd=7, anchor=None,png=True,  m1=1,m2=4,m3=1,ncol=None):
    if ncol==None:
        if teda.gCreated<5: ncol=1
        else: ncol=2
    if png:
        ext = '.png'
    else:
        ext = '.eps'
    x = teda.cycleP
    HI = teda.HI
    eolHI = teda.eol
    startX=teda.nI-2
    startY=0.15
    endX=teda.cycleP[-1]+2
    endY=np.max(teda.HI)*1.025
    activation = []
    for arr in teda.cloud_activation2:
        aux = np.array([None for j in range(teda.gCreated+1)])
        for k in range(len(arr)):
            aux[int(arr[k])] = int(arr[k])
        activation.append(aux)
    activation = np.array(activation).T
    qtd = len(activation)-1
    names = [f'G{i+1}' for i in range(qtd)]
    xr,yr = [[] for i in range(qtd)],[[] for i in range(qtd)]

    for i in range(qtd):
        gran = activation[i+1]
        for l in range(len(gran)):
            if gran[l] ==i+1:
                yr[i].append(HI[l])
                xr[i].append(x[l])
 
    plt.figure(figsize=(w, h))
    for i in range(len(xr)):
        plt.plot(xr[i],yr[i],linestyle=' ',linewidth=lnwdth, marker='o', markersize = m1,label = names[i])
    plt.plot([0,endX],[eolHI,eolHI], color='black', linewidth=lnwdth, linestyle=':')
    plt.plot([teda.eolX,teda.eolX],[-1,1], color='black', linewidth=lnwdth, linestyle=':')
    plt.plot(teda.eolX, eolHI, marker='x', color='black', markersize=m2, linestyle='',markeredgewidth=m3, label='EOL')
    plt.xlim(startX, endX)
    plt.ylim(startY, endY)
    plt.xticks( fontsize=ftcks, color='black')
    plt.yticks( fontsize=ftcks, color='black')
    plt.xlabel("Cycle",fontsize=flbl)  # Nome do eixo X
    plt.ylabel("HI/Cycle",fontsize=flbl)  # Nome do eixo Y
    plt.title(f'{name} HI',fontsize=fttl)  # Define o título do gráfico
    plt.grid(False)  # Adiciona grade ao gráfico
    plt.legend(fontsize=flgnd,framealpha=0.85,loc = 'center left',bbox_to_anchor=anchor, ncol=ncol)
    plt.tight_layout(rect=rect) 
    if out != None and name != None:
        plt.savefig(out+'HI_'+name+ext, dpi=500,transparent=False)
    plt.show()  

'''def plot_DSI(teda,w=6,h=4,rect =[0,0,1,1],out=None,name=None,lnwdth=0.75,ftcks=7, flbl=8, fttl=8.5, 
            flgnd=7, anchor=None,png=True, m1=1,m2=4,m3=1,ncol=None):
    if ncol==None:
        if teda.gCreated<5: ncol=1
        else: ncol=2
    if png:
        ext = '.png'
    else:
        ext = '.eps'
    x = teda.cycleP
    DSI = teda.DSI
    eolDSI = teda.eolDSI
    startX=teda.nI-2
    startY=-np.min(teda.DSI)*5
    endX=teda.cycleP[-1]+2
    endY=np.max(teda.DSI)*1.025

    activation = []
    for arr in teda.cloud_activation2:
        aux = np.array([None for j in range(teda.gCreated+1)])
        for k in range(len(arr)):
            aux[int(arr[k])] = int(arr[k])
        activation.append(aux)
    activation = np.array(activation).T
    qtd = len(activation)-1
    names = [f'G{i+1}' for i in range(qtd)]
    xr,yr = [[] for i in range(qtd)],[[] for i in range(qtd)]

    for i in range(qtd):
        gran = activation[i+1]
        for l in range(len(gran)):
            if gran[l] ==i+1:
                yr[i].append(DSI[l])
                xr[i].append(x[l])
 
    plt.figure(figsize=(w, h))
    for i in range(len(xr)):
        plt.plot(xr[i],yr[i],linestyle=' ',linewidth=lnwdth, marker='o', markersize = m1,label = names[i])
    plt.plot([0,endX],[eolDSI,eolDSI], color='black', linewidth=lnwdth, linestyle=':')
    plt.plot([teda.eolX,teda.eolX],[-0.1,1], color='black', linewidth=lnwdth, linestyle=':')
    plt.plot(teda.eolX, eolDSI, marker='x', color='black', markersize=m2, linestyle='',markeredgewidth=m3, label='EOL')
    #plt.xlim(startX, endX)
    #plt.ylim(startY, endY)
    plt.xticks( fontsize=ftcks, color='black')
    plt.yticks( fontsize=ftcks, color='black')
    plt.xlabel("Cycle",fontsize=flbl)  # Nome do eixo X
    plt.ylabel("DSI/Cycle",fontsize=flbl)  # Nome do eixo Y
    plt.title(f'{name} DSI',fontsize=fttl)  # Define o título do gráfico
    plt.grid(False)  # Adiciona grade ao gráfico
    plt.legend(fontsize=flgnd,framealpha=0.85,loc = 'upper right',bbox_to_anchor=anchor, ncol=ncol)
    plt.tight_layout(rect=rect) 
    if out != None and name != None:
        plt.savefig(out+'DSI_'+name+ext, dpi=500,transparent=False)
    plt.show()  

def plot_multiple_HI(teda_list, w=6, h=4,title_check=True, lnwdth=0.75, ftcks=7, flbl=8, fttl=8.5, 
            flgnd=7, m1=1, m2=4, m3=1, bearings_id=None, png=True, out=None, rect=[-0.025, 0.06, 1.02, 1.1]):
    n = len(teda_list)

    if png: ext = '.png'
    else: ext = '.eps'

    fig, axes = plt.subplots(1, n, figsize=(w, h), squeeze=False)

    # Identifica o teda com maior número de gCreated e seu índice
    max_idx = max(range(n), key=lambda i: teda_list[i].gCreated)
    teda_max = teda_list[max_idx]

    for idx, teda in enumerate(teda_list):
        ax = axes[0, idx]
        x = teda.cycleP
        DSI = teda.HI
        eolDSI = teda.eol
        startX = teda.nI-4
        startY = -0.05
        endX = teda.cycleP[-1] + 4
        endY = 1.03+1

        # Processa ativações
        activation = []
        for arr in teda.cloud_activation2:
            aux = np.array([None for _ in range(teda.gCreated + 1)])
            for k in range(len(arr)):
                aux[int(arr[k])] = int(arr[k])
            activation.append(aux)
        activation = np.array(activation).T
        qtd = len(activation) - 1
        names = [f'G{i + 1}' for i in range(qtd)]
        xr, yr = [[] for _ in range(qtd)], [[] for _ in range(qtd)]

        for i in range(qtd):
            gran = activation[i + 1]
            for l in range(len(gran)):
                if gran[l] == i + 1:
                    yr[i].append(DSI[l])
                    xr[i].append(x[l])

        # Plot individual
        for i in range(len(xr)):
            ax.plot(xr[i], yr[i], linestyle=' ', linewidth=lnwdth,
                    marker='o', markersize=m1, label=names[i])
        ax.plot([0, endX], [eolDSI, eolDSI], color='black', linewidth=lnwdth, linestyle=':')
        ax.plot([teda.eolX, teda.eolX], [-1, 1], color='black', linewidth=lnwdth, linestyle=':')
        ax.plot(teda.eolX, eolDSI, marker='x', color='black', markersize=m2, linestyle='',
                markeredgewidth=m3, label='EOL')

        ax.set_xlim(startX, endX)
        ax.set_ylim(startY, endY)
        ax.tick_params(axis='both', labelsize=ftcks)
        ax.set_xlabel("Ciclo", fontsize=flbl)
        ax.set_ylabel("IS/Ciclo", fontsize=flbl)
        if idx > 0:
            ax.set_ylabel('')
            ax.tick_params(labelleft=False,labelsize=5,axis='y',length=0.1,)

        if title_check: ax.set_title(f'{bearings_id[idx]}', fontsize=fttl)
        else:
            ax.annotate(bearings_id[idx],
                xy=(0, 0),                # canto superior direito
                xycoords='axes fraction',  # usa coordenadas normalizadas
                xytext=(5, 5),         # desloca um pouco para dentro
                textcoords='offset points',
                fontsize=flgnd,
                color='black',
                ha='left', va='bottom',      # alinha o texto à direita e ao topo
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='black', alpha=1))
        ax.grid(False)

    # Usar os handles reais da instância com maior gCreated
    ax_max = axes[0, max_idx]
    handles, labels = ax_max.get_legend_handles_labels()

    fig.legend(handles, labels, loc='lower center', ncol=len(labels), fontsize=flgnd, framealpha=0.85,columnspacing=0.7)
    plt.suptitle('IS Granular', fontsize=10)
    plt.tight_layout(rect=rect)
    plt.subplots_adjust(wspace=0.05)

    if out is not None:
        plt.savefig(out + 'Bearings_HI' + ext, dpi=500, transparent=False)

    plt.show()'''

def plot_multiple_DSI(teda_list, w=6, h=4, lnwdth=0.75, ftcks=7, flbl=8.5, fttl=8.0, 
            flgnd=7, m1=1, m2=4, m3=1, bearings=None, png=True, out=None, rect=[-0.015, 0.06, 1.02, 1.1]):
    n = len(teda_list)

    if png: ext = '.png'
    else: ext = '.eps'

    fig, axes = plt.subplots(1, n, figsize=(w, h), squeeze=False)

    # Identifica o teda com maior número de gCreated e seu índice
    max_idx = max(range(n), key=lambda i: teda_list[i].gCreated)
    teda_max = teda_list[max_idx]

    for idx, teda in enumerate(teda_list):
        ax = axes[0, idx]
        x = teda.cycleP
        DSI = teda.DSI
        eolDSI = teda.eolDSI
        startX = teda.nI-3
        startY = -0.05
        endX = teda.cycleP[-1] + 4
        endY = 0.95

        # Processa ativações
        activation = []
        for arr in teda.cloud_activation2:
            aux = np.array([None for _ in range(teda.gCreated + 1)])
            for k in range(len(arr)):
                aux[int(arr[k])] = int(arr[k])
            activation.append(aux)
        activation = np.array(activation).T
        qtd = len(activation) - 1
        names = [f'G{i + 1}' for i in range(qtd)]
        xr, yr = [[] for _ in range(qtd)], [[] for _ in range(qtd)]

        for i in range(qtd):
            gran = activation[i + 1]
            for l in range(len(gran)):
                if gran[l] == i + 1:
                    yr[i].append(DSI[l])
                    xr[i].append(x[l])

        # Plot individual
        for i in range(len(xr)):
            ax.plot(xr[i], yr[i], linestyle=' ', linewidth=lnwdth,
                    marker='o', markersize=m1, label=names[i])
        ax.plot([0, endX], [eolDSI, eolDSI], color='black', linewidth=lnwdth, linestyle=':')
        ax.plot([teda.eolX, teda.eolX], [-1, 1], color='black', linewidth=lnwdth, linestyle=':')
        ax.plot(teda.eolX, eolDSI, marker='x', color='black', markersize=m2, linestyle='',
                markeredgewidth=m3, label='EOL')

        ax.set_xlim(startX, endX)
        ax.set_ylim(startY, endY)
        ax.tick_params(axis='both', labelsize=ftcks)
        ax.set_xlabel("Ciclo", fontsize=flbl)
        ax.set_ylabel("IED/Ciclo", fontsize=flbl)
        if idx > 0:
            ax.set_ylabel('')
            ax.tick_params(labelleft=False,labelsize=5,axis='y',length=0.1,)
        ax.set_title(f'{bearings[idx]}', fontsize=fttl - 1)
        ax.grid(False)

    # Usar os handles reais da instância com maior gCreated
    ax_max = axes[0, max_idx]
    handles, labels = ax_max.get_legend_handles_labels()

    fig.legend(handles, labels, loc='lower center', ncol=len(labels), fontsize=flgnd, framealpha=0.85,columnspacing=0.7)
    plt.suptitle('IED Granular', fontsize=10)
    plt.tight_layout(rect=rect)
    plt.subplots_adjust(wspace=0.05)

    if out is not None:
        plt.savefig(out + 'Bearings_DSI' + ext, dpi=500, transparent=False)

    plt.show()


def plot_multiple_HIandDSI(teda_list, w=cm(14), h=cm(10),title_check=True, lnwdth=0.75, ftcks=7,
                            flbl=8, fttl=8, flgnd=7, m1=2, m2=5, m3=1.2,
                              bearings_id=None, png=True, out=None, 
                              rect=[-0.025, 0.06, 1.02, 1.1], title='IED e IS Granulares'):
    n = len(teda_list)

    if png: ext = '.png'
    else: ext = '.eps'

    fig, axes = plt.subplots(2, n, figsize=(w, h), squeeze=False)

    # Identifica o teda com maior número de gCreated e seu índice
    max_idx = max(range(n), key=lambda i: teda_list[i].gCreated)
    teda_max = teda_list[max_idx]

    for idx, teda in enumerate(teda_list):
        ax = axes[1, idx]
        x = teda.cycleP
        DSI = teda.HI
        eolDSI = teda.eol
        startX = teda.nI-4
        startY = -0.05
        endX = teda.cycleP[-1] + 4
        endY = 0.99

        # Processa ativações
        activation = []
        for arr in teda.cloud_activation2:
            aux = np.array([None for _ in range(teda.gCreated + 1)])
            for k in range(len(arr)):
                aux[int(arr[k])] = int(arr[k])
            activation.append(aux)
        activation = np.array(activation).T
        qtd = len(activation) - 1
        names = [f'G{i + 1}' for i in range(qtd)]
        xr, yr = [[] for _ in range(qtd)], [[] for _ in range(qtd)]

        for i in range(qtd):
            gran = activation[i + 1]
            for l in range(len(gran)):
                if gran[l] == i + 1:
                    yr[i].append(DSI[l])
                    xr[i].append(x[l])

        # Plot individual
        for i in range(len(xr)):
            ax.plot(xr[i], yr[i], linestyle=' ', linewidth=lnwdth,
                    marker='o', markersize=m1, label=names[i])
        ax.plot([0, endX], [eolDSI, eolDSI], color='black', linewidth=lnwdth, linestyle=':')
        ax.plot([teda.eolX, teda.eolX], [-1, 1], color='black', linewidth=lnwdth, linestyle=':')
        ax.plot(teda.eolX, eolDSI, marker='x', color='black', markersize=m2, linestyle='',
                markeredgewidth=m3, label='FV')

        yticks = [i * 0.2 for i in range(12)] + [0.3]

        if len(x)>=80: xticks = [i * 25 for i in range(12)]
        if len(x)<80: xticks = [i * 10 for i in range(12)]

        ax.set_yticks(sorted(yticks))
        ax.set_xticks(sorted(xticks))
        ax.set_xlim(startX, endX)
        ax.set_ylim(startY, endY)
        ax.tick_params(axis='both', labelsize=ftcks)
        ax.set_xlabel("Ciclo", fontsize=flbl)
        ax.set_ylabel("IS/Ciclo", fontsize=flbl)
        if idx > 0:
            ax.set_ylabel('')
            ax.tick_params(labelleft=False,labelsize=5,axis='y',length=0.1,)

        if title_check: ax.set_title(f'{bearings_id[idx]}', fontsize=fttl)
        else:
            ax.annotate(bearings_id[idx],
                xy=(0, 0),                # canto superior direito
                xycoords='axes fraction',  # usa coordenadas normalizadas
                xytext=(5, 5),         # desloca um pouco para dentro
                textcoords='offset points',
                fontsize=flgnd,
                color='black',
                ha='left', va='bottom',      # alinha o texto à direita e ao topo
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='black', alpha=1))
        ax.grid(False)

    for idx, teda in enumerate(teda_list):
        ax = axes[0, idx]
        x = teda.cycleP
        DSI = teda.DSI
        eolDSI = teda.eolDSI
        startX = teda.nI-3
        startY = -0.05
        endX = teda.cycleP[-1] + 4
        endY = 0.95

        # Processa ativações
        activation = []
        for arr in teda.cloud_activation2:
            aux = np.array([None for _ in range(teda.gCreated + 1)])
            for k in range(len(arr)):
                aux[int(arr[k])] = int(arr[k])
            activation.append(aux)
        activation = np.array(activation).T
        qtd = len(activation) - 1
        names = [f'G{i + 1}' for i in range(qtd)]
        xr, yr = [[] for _ in range(qtd)], [[] for _ in range(qtd)]

        for i in range(qtd):
            gran = activation[i + 1]
            for l in range(len(gran)):
                if gran[l] == i + 1:
                    yr[i].append(DSI[l])
                    xr[i].append(x[l])

        # Plot individual
        for i in range(len(xr)):
            ax.plot(xr[i], yr[i], linestyle=' ', linewidth=lnwdth,
                    marker='o', markersize=m1, label=names[i])
        ax.plot([0, endX], [eolDSI, eolDSI], color='black', linewidth=lnwdth, linestyle=':')
        ax.plot([teda.eolX, teda.eolX], [-1, 1], color='black', linewidth=lnwdth, linestyle=':')
        ax.plot(teda.eolX, eolDSI, marker='x', color='black', markersize=m2, linestyle='',
                markeredgewidth=m3, label='FV')

        if len(x)>=80: xticks = [i * 25 for i in range(12)]
        if len(x)<80: xticks = [i * 10 for i in range(12)]

        ax.set_yticks(sorted(yticks))
        ax.set_xticks(sorted(xticks))
        ax.set_xlim(startX, endX)
        ax.set_ylim(startY, endY)
        ax.tick_params(axis='both', labelsize=ftcks)
        #ax.set_xlabel("Cycle", fontsize=flbl)
        ax.set_ylabel("IED/Ciclo", fontsize=flbl)
        if idx > 0:
            ax.set_ylabel('')
            ax.tick_params(labelleft=False,labelsize=5,axis='y',length=0.1,)
        if title_check: ax.set_title(f'{bearings_id[idx]}', fontsize=fttl)
        else:
            ax.annotate(bearings_id[idx],
                xy=(0, 0),                # canto superior direito
                xycoords='axes fraction',  # usa coordenadas normalizadas
                xytext=(5, 5),         # desloca um pouco para dentro
                textcoords='offset points',
                fontsize=flgnd,
                color='black',
                ha='left', va='bottom',      # alinha o texto à direita e ao topo
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='black', alpha=1))
        ax.grid(False)

    # Usar os handles reais da instância com maior gCreated
    ax_max = axes[0, max_idx]
    handles, labels = ax_max.get_legend_handles_labels()

    fig.legend(handles, labels, loc='lower center', ncol=len(labels), fontsize=flgnd, framealpha=0.85,columnspacing=0.7)
    plt.suptitle(title, fontsize=10)
    plt.tight_layout(rect=rect)
    plt.subplots_adjust(wspace=0.05,hspace=0.3)

    if out is not None:
        plt.savefig(out + 'RLRNN_HiDsi' + '.pdf', dpi=500, transparent=False)

    plt.show()

def metrics(teda, w=6, h=4, out=None, name=None, lnwdth=2, ftcks=14, flbl=16, fttl=18, flgnd=14):
    rulR = np.array(teda.rulR)
    rulP = np.array(teda.rulP)

    rmse = []
    mae = []
    for i in range(1, len(rulR)):  # Começa de 1 para evitar vetores vazios
        rmse.append(np.sqrt(mean_squared_error(rulR[:i], rulP[:i])))
    for i in range(1,len(rulR)+1):
      mae.append((mean_absolute_error(rulR[:i], rulP[:i])))
    
    # Cria uma figura com 2 gráficos lado a lado
    fig, axes = plt.subplots(1, 2, figsize=(w, h))

    # Primeiro gráfico: RMSE
    axes[0].plot(rmse, linewidth=lnwdth)
    axes[0].set_title(f'{name[:-4]}: \n RUL Prediction RMSE',fontsize=fttl)
    axes[0].set_xlabel('Cycle', fontsize=flbl)
    axes[0].set_ylabel('RMSE', fontsize=flbl)
    axes[0].grid(True, linestyle='--', linewidth=0.5)
    axes[0].tick_params(labelsize=ftcks)

    # Segundo gráfico: rulR vs rulP
    axes[1].plot(mae, linewidth=lnwdth)
    axes[1].set_title(f'{name[:-4]}: \n RUL Prediction MAE',fontsize=fttl)
    axes[1].set_xlabel('Cycle', fontsize=flbl)
    axes[1].set_ylabel('MAE', fontsize=flbl)
    axes[1].grid(True, linestyle='--', linewidth=0.5)
    axes[1].tick_params(labelsize=ftcks)

    plt.tight_layout()

    # Salva se desejar
    if out is not None and name is not None:
        plt.savefig(out + 'Performance_'+name, dpi=500)
    
    plt.show()

def metric2(teda, w=6, h=4, out=None, name=None, lnwdth=2, ftcks=14, flbl=16, fttl=18, flgnd=14):
    rulR = np.array(teda.rulR)
    rulP = np.array(teda.rulP)

    rmse = []
    mae = []
    for i in range(1, len(rulR)):  # Começa de 1 para evitar vetores vazios
        rmse.append(np.sqrt(mean_squared_error(rulR[:i], rulP[:i])))
    for i in range(1,len(rulR)+1):
      mae.append((mean_absolute_error(rulR[:i], rulP[:i])))
    
    # Cria uma figura com 2 gráficos lado a lado
    plt.figure(figsize=(w, h))

    # Primeiro gráfico: RMSE
    plt.plot(rmse,color='blue',linewidth=lnwdth,label='RMSE')
    plt.plot(mae,color='red',linewidth=lnwdth,label='MAE')

    plt.xticks( fontsize=ftcks, color='black')
    plt.yticks( fontsize=ftcks, color='black')
    plt.xlabel("Cycle",fontsize=flbl)  # Nome do eixo X
    plt.ylabel("Metric Value",fontsize=flbl)  # Nome do eixo Y

    plt.title(f'{name[:-4]}:\nPerformance',fontsize=fttl)  # Define o título do gráfico
    plt.grid(True)  # Adiciona grade ao gráfico
    plt.legend(fontsize=flgnd,framealpha=1,loc='upper right')
    plt.tight_layout()

    # Salva se desejar
    if out is not None and name is not None:
        plt.savefig(out + 'Performance_'+name, dpi=500)
    
    plt.show()

def plot_multiple_RMSE(teda_list, w=6, h=2, lnwdth=0.75,
                        ftcks=7, flbl=8, fttl=8.0, flgnd=7,
                        m1=1, m2=4, m3=1,
                        bearings_id=None, png=True,title_check=True,
                        out=None, rect=[-0.015, 0.06, 1.02, 1.1]):
    n = len(teda_list)

    if png: ext = '.png'
    else: ext = '.eps'

    fig, axes = plt.subplots(1, n, figsize=(w, h), squeeze=False)

    # Identifica o teda com maior número de gCreated e seu índice
    max_idx = max(range(n), key=lambda i: teda_list[i].gCreated)
    teda_max = teda_list[max_idx]
    p1,p2,p3,p4 = 0.25,0.5,0.75,1
    for idx, teda in enumerate(teda_list):
        ax = axes[0, idx]
        
        x,y = teda.RMSE()
        ax.plot(x,y, color='blue', linewidth=lnwdth,marker='o',label='RMSE',markersize=m1)
        ax.tick_params(axis='both', labelsize=ftcks)
        if len(x) >=80: xticks = [i * 35 for i in range(10)]
        if len(x) <80: xticks = [i * 10 for i in range(10)]
        yticks = [i * 5 for i in range(10)]
        ax.set_xticks(sorted(xticks))
        ax.set_yticks(sorted(yticks))
        ax.set_xlim(x[0]-5, x[-1]+5)
        if len(x) <80: xticks = ax.set_xlim(x[0]-2, x[-1]+2)
        ax.set_ylim(0, 15)
        ax.set_xlabel("Ciclo", fontsize=flbl)
        ax.set_ylabel("RMSE/Ciclo", fontsize=flbl)
        if idx > 0:
            ax.set_ylabel('')
            ax.tick_params(labelleft=False,labelsize=5,axis='y',length=0.1,)
        if title_check: ax.set_title(f'{bearings_id[idx]}', fontsize=fttl)
        else:
            ax.annotate(bearings_id[idx],
                xy=(1, 1),                # canto superior direito
                xycoords='axes fraction',  # usa coordenadas normalizadas
                xytext=(-5, -5),         # desloca um pouco para dentro
                textcoords='offset points',
                fontsize=flgnd,
                color='black',
                ha='right', va='top',      # alinha o texto à direita e ao topo
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='black', alpha=1))
        ax.grid(True)

    # Usar os handles reais da instância com maior gCreated
    ax_max = axes[0, max_idx]
    handles, labels = ax_max.get_legend_handles_labels()

    #fig.legend(handles, labels, loc='lower center', ncol=len(labels), fontsize=flgnd, framealpha=0.85,columnspacing=0.7)
    plt.suptitle('Predição de RUL: RMSE', fontsize=10)
    plt.tight_layout(rect=rect)
    plt.subplots_adjust(wspace=0.05)

    if out is not None:
        plt.savefig(out + 'RLRNN_RMSE' + '.pdf', dpi=500, transparent=False)

    plt.show()

def _plot_RUL_CI_on_ax(ax, teda,startX=None, name='Name', lw1=1, lw2=0.75, ftcks=7, flbl=8, fttl=8, flgnd=7, m1=1, m2=5, m3=1.5):
    activation = []
    for arr in teda.cloud_activation2:
        aux = np.array([None for _ in range(teda.gCreated+1)])
        for k in range(len(arr)):
            aux[int(arr[k])] = int(arr[k])
        activation.append(aux)
    activation = np.array(activation).T
    qtd = len(activation) - 1
    names = [f'G{i+1}' for i in range(qtd)]
    xr, yr = [[] for _ in range(qtd)], [[] for _ in range(qtd)]

    eolRUL = teda.rulP[int(teda.eolX - teda.nI)]
    rulR, rulP, rulL, rulU = teda.rulR, teda.rulP, teda.rulL, teda.rulU
    x = teda.cycleP

    for i in range(qtd):
        gran = activation[i+1]
        for l in range(len(gran)):
            if gran[l] == i+1:
                yr[i].append(rulP[l])
                xr[i].append(x[l])

    if startX==None:
        startX = teda.cycleP[int(np.where(teda.rulP == np.max(teda.rulP) - 1)[0][0])]+1
    endX = int(teda.eolX)
    startY = 0
    endY = np.max(teda.rulP) - 2.5

    ax.plot(x, rulR, '-', linewidth=lw1, color='black', label="Real RUL")
    ax.plot(x, rulP, '-', linewidth=lw2, color='blue', label="Predicted RUL")
    ax.plot(x, rulU, '--', linewidth=lw1, color='blue')
    ax.plot(x, rulL, '--', linewidth=lw1, color='blue')
    ax.fill_between(x, 0.8 * rulR, 1.2 * rulR, color='skyblue', alpha=0.15, label="Tolerance 20%")
    ax.fill_between(x, rulL, rulU, color='lightgray', alpha=0.25, label="Uncertainty")

    for i in range(len(xr)):
        ax.plot(xr[i], yr[i], linestyle=' ', marker='o', markersize=m1*2, label=names[i])

    ax.plot(teda.eolX, eolRUL, marker='x', color='black', markersize=m2, linestyle='', markeredgewidth=m3, label='EOL')
    ax.plot([teda.eolX, teda.eolX], [-200, +200], color='black', linewidth=lw2, linestyle=':')
    ax.plot([-200, +200], [eolRUL, eolRUL], color='black', linewidth=lw2, linestyle=':')
    ax.set_xlim(startX, endX + 1)
    ax.set_ylim(startY, endY + 1)
    ax.tick_params(axis='both', labelsize=ftcks, colors='black')
    ax.set_xlabel("Ciclo", fontsize=flbl)
    ax.set_ylabel("RUL/Ciclo", fontsize=flbl)
    ax.set_title(f'{name}', fontsize=fttl)
    ax.grid(True, linewidth=0.5)

    handles, labels = ax.get_legend_handles_labels()
    return handles, labels


def _plot_HI_on_ax(ax, teda, name=None, lnwdth=0.75, ftcks=7, flbl=8, fttl=8, flgnd=7, m1=1, m2=5, m3=1.5):
    x = teda.cycleP
    HI = teda.HI
    eolHI = teda.eol
    startX = teda.nI - 2
    startY = 0.15
    endX = x[-1] + 2
    endY = np.max(HI) * 1.025

    activation = []
    for arr in teda.cloud_activation2:
        aux = np.array([None for _ in range(teda.gCreated + 1)])
        for k in range(len(arr)):
            aux[int(arr[k])] = int(arr[k])
        activation.append(aux)
    activation = np.array(activation).T

    qtd = len(activation) - 1
    names = [f'G{i+1}' for i in range(qtd)]
    xr, yr = [[] for _ in range(qtd)], [[] for _ in range(qtd)]

    for i in range(qtd):
        gran = activation[i+1]
        for l in range(len(gran)):
            if gran[l] == i+1:
                yr[i].append(HI[l])
                xr[i].append(x[l])

    for i in range(len(xr)):
        ax.plot(xr[i], yr[i], linestyle=' ', linewidth=lnwdth, marker='o', markersize=m1, label=names[i])

    ax.plot([0, endX], [eolHI, eolHI], color='black', linewidth=lnwdth, linestyle=':')
    ax.plot([teda.eolX, teda.eolX], [-1, 1], color='black', linewidth=lnwdth, linestyle=':')
    ax.plot(teda.eolX, eolHI, marker='x', color='black', markersize=m2, linestyle='', markeredgewidth=m3, label='EOL')

    ax.set_xlim(startX, endX)
    ax.set_ylim(startY, endY)
    ax.tick_params(axis='both', labelsize=ftcks, colors='black')
    ax.set_xlabel("Ciclo", fontsize=flbl)
    ax.set_ylabel("IS/Ciclo", fontsize=flbl)
    ax.set_title(f'{name}', fontsize=fttl)
    ax.grid(False)


def _plot_DSI_on_ax(ax, teda, name=None, lnwdth=0.75, ftcks=7, flbl=8, fttl=8, flgnd=7, m1=1, m2=5, m3=1.5):
    x = teda.cycleP
    DSI = teda.DSI
    eolDSI = teda.eolDSI
    startX = teda.nI - 2
    startY = np.min(DSI) -0.025
    endX = x[-1] + 2
    endY = np.max(DSI) * 1.025

    activation = []
    for arr in teda.cloud_activation2:
        aux = np.array([None for _ in range(teda.gCreated + 1)])
        for k in range(len(arr)):
            aux[int(arr[k])] = int(arr[k])
        activation.append(aux)
    activation = np.array(activation).T

    qtd = len(activation) - 1
    names = [f'G{i+1}' for i in range(qtd)]
    xr, yr = [[] for _ in range(qtd)], [[] for _ in range(qtd)]

    for i in range(qtd):
        gran = activation[i+1]
        for l in range(len(gran)):
            if gran[l] == i+1:
                yr[i].append(DSI[l])
                xr[i].append(x[l])

    for i in range(len(xr)):
        ax.plot(xr[i], yr[i], linestyle=' ', linewidth=lnwdth, marker='o', markersize=m1, label=names[i])

    ax.plot([0, endX], [eolDSI, eolDSI], color='black', linewidth=lnwdth, linestyle=':')
    ax.plot([teda.eolX, teda.eolX], [-1, 1], color='black', linewidth=lnwdth, linestyle=':')
    ax.plot(teda.eolX, eolDSI, marker='x', color='black', markersize=m2, linestyle='', markeredgewidth=m3, label='EOL')

    ax.set_xlim(startX, endX)
    ax.set_ylim(startY, endY)
    ax.tick_params(axis='both', labelsize=ftcks, colors='black')
    ax.set_xlabel("Cycle", fontsize=flbl)
    ax.set_ylabel("DSI/Cycle", fontsize=flbl)
    ax.set_title(f'{name}', fontsize=fttl)
    ax.grid(False)


def plot_RUL_HI_DSI_side_by_side(teda,startX=None, name="Name", w=cm(14), h=cm(6), out=None, png=True, rect=[-0.025, 0.09, 1.025, 1.08]):
    fig, axes = plt.subplots(1, 3, figsize=(w, h), gridspec_kw={'width_ratios': [1.5, 1.5, 3]})

    # Plot subplots e captura da legenda apenas do primeiro
    _plot_DSI_on_ax(axes[0], teda, name='a) DSI Granular')
    _plot_HI_on_ax(axes[1], teda, name='b) HI Granular HI')
    handles, labels = _plot_RUL_CI_on_ax(axes[2], teda, startX=startX,name='c) Granular RUL prediction')

    plt.suptitle(name, fontsize=10)

    # Legenda horizontal centralizada abaixo da figura
    if len(labels)< 8: ncol=len(labels)
    else: ncol=7
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.01),
               ncol=ncol, fontsize=7, framealpha=0.85,
               columnspacing=0.5, handletextpad=0.5)

    plt.tight_layout(rect=rect)
    plt.subplots_adjust(wspace=0.35)
    if out is not None:
        ext = '.png' if png else '.eps'
        plt.savefig(out + name + ext, dpi=500, transparent=True)

    plt.show()

def plot_RUL_ax(ax,teda, startX=None, startY=None, endX=None, endY=None,
                anchor=None, out=None, name='Name',
                lw1=1.25, lw2=1, mk1=5, mk2=1.5, ftcks=8, flbl=10, fttl=8, flgnd=8,
                dotsize=2, loc=None, ncol=None, tol=30,
                title=True, xlabel=True, ylabel=True):

    if ncol is None:
        ncol = 2 if teda.gCreated > 4 else 1

    rulR = teda.rulR
    rulP = teda.rulP
    rulL = teda.rulL
    rulU = teda.rulU
    eolRUL = teda.rulP[int(teda.eolX - teda.nI)]
    x = teda.cycleP
    end = np.where(teda.cycleP == teda.eolX)[0][0] + 1

    size = int(teda.eolX/6)
    while size%5!=0:
        size=size+1

    # Organizando os dados por granulação
    activation = []
    for arr in teda.cloud_activation2[:end]:
        aux = np.array([None for _ in range(teda.gCreated + 1)])
        for k in range(len(arr)):
            aux[int(arr[k])] = int(arr[k])
        activation.append(aux)
    activation = np.array(activation).T
    qtd = len(activation) - 1

    names = [f'G{i + 1}' for i in range(qtd)]
    xr, yr = [[] for _ in range(qtd)], [[] for _ in range(qtd)]
    for i in range(qtd):
        gran = activation[i + 1]
        for l in range(len(gran)):
            if gran[l] == i + 1:
                yr[i].append(rulP[l])
                xr[i].append(x[l])

    # Limites dos eixos
    if endX is None:
        if len(x) >= 60: endX=x[-1]+0.5
        elif len(x) < 60: endX=x[-1]+0.5
    if startX is None:
        if len(x) >= 60: startX=x[-1]*0.15
        elif len(x) < 60: startX=x[0]
    if startY is None:
        if rulR[0] >= 90: startY=eolRUL - 10
        elif rulR[0] < 90: startY = eolRUL - 5
    if endY is None:
        endY = np.max(rulR)*1
    
    # Linhas principais
    ax.fill_between(x[:], (1 - tol / 100) * rulR[:], (1 + tol / 100) * rulR[:],
                    color='gray', alpha=0.6, label=f"Tolerância \u00B1{tol}%", linewidth=lw1)
    ax.fill_between(x[:end], rulL[:end], rulU[:end], color='skyblue', alpha=0.5, label="Incerteza",)
    ax.plot(x[:], rulR[:], linestyle='-', linewidth=lw1*0.8, color='black', label="RUL Real")
    ax.plot(x[:end], rulP[:end], linestyle='-', marker='o', markersize=dotsize, linewidth=lw1, color='blue', label="RUL Predita")
    ax.plot(x[:end], rulU[:end], linestyle='-', linewidth=lw1, color='blue')
    ax.plot(x[:end], rulL[:end], linestyle='-', linewidth=lw1, color='blue')
    ax.plot([teda.eolX, teda.eolX], [-1, np.max(teda.rulU*20) * 1.2], color='black', linestyle=':', linewidth=lw2)
    ax.plot([-200, 200], [eolRUL, eolRUL], color='black', linestyle=':', linewidth=lw2)

    for i in range(len(xr)):
        ax.plot(xr[i], yr[i], linestyle=' ', marker='o', markersize=dotsize, label=names[i])

    ax.plot(teda.eolX, eolRUL, marker='x', color='black', markersize=mk1,
            linestyle='', markeredgewidth=mk2, label='FV')

    # Ajustes visuais
    if len(teda.cycleP) >=80: xticks = [i * 15 for i in range(10)]
    if len(teda.cycleP) <80: xticks = [i * 5 for i in range(60)] 

    if teda.eolX not in xticks:
        xticks=xticks+[teda.eolX]


    if (teda.rulR[0]) >=80: 
        yticks = [i * 30 for i in range(1,20)]+[eolRUL]
        #endY=np.max(teda.rulU[0:])*1.3
    if (teda.rulR[0]) <80: 
        yticks = [i * 10 for i in range(1,20)]+[eolRUL]
        #endY=np.max(teda.rulU[0:])*1.3
    
        
    ax.set_xticks(sorted(xticks))
    ax.set_yticks(sorted(yticks))
    ax.set_xlim(startX, endX)
    ax.set_ylim(startY, endY)
    if xlabel: ax.set_xlabel("Ciclo", fontsize=flbl)
    if ylabel: ax.set_ylabel("RUL/Ciclo", fontsize=flbl)
    
    if title: ax.set_title(f'{name}', fontsize=fttl)
    else:
        ax.annotate(name,
            xy=(1, 1),                # canto superior direito
            xycoords='axes fraction',  # usa coordenadas normalizadas
            xytext=(-5, -5),         # desloca um pouco para dentro
            textcoords='offset points',
            fontsize=flgnd,
            color='black',
            ha='right', va='top',      # alinha o texto à direita e ao topo
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='black', alpha=1))
    
    ax.tick_params(axis='both', labelsize=ftcks, colors='black')
    ax.grid(True, linewidth=0.5)
    handles, labels = ax.get_legend_handles_labels()
    return handles, labels

def plot_RUL_GRID(tedas,startX=None,name='Bearings',title='Predição Granular de RUL' ,bearings_id=None,
                                  w=cm(14), h=cm(12), out=None, png=True,
                                    rect=[-0.025,0.06,1.025,1.02]):
    
    ncols = 3
    nrows = int(len(tedas)/ncols)
    handles, labels=[],[]
    ylabel= True
    if bearings_id==None: bearings_id=bearings_id=[f'Bearing {i+1}'for i in range(ncols)]
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, h), gridspec_kw={'width_ratios': [ncols for i in range(ncols)]})

    if nrows==1:
        for j in range(ncols):
            if j>0: ylabel=False
            handles1, labels1 = plot_RUL_ax(axes[j], tedas[j], 
                                    name=bearings_id[j],ylabel=ylabel, title=False)
            handles.append(handles1)
            labels.append(labels1)
    
    if nrows>1:
        xlabel=False
        for i in range(nrows):
            ylabel=True
            for j in range(ncols):
                if j>0: ylabel=False
                if i==nrows-1: xlabel=True
                handles1, labels1 = plot_RUL_ax(axes[i,j], tedas[j+(ncols*i)], 
                                        name=bearings_id[j+(ncols*i)],xlabel=xlabel,ylabel=ylabel, title=False)
                handles.append(handles1)
                labels.append(labels1)

    id = max(enumerate(labels), key=lambda x: len(x[1]))[0]

    plt.suptitle(title, fontsize=10)
    if len(labels[id])< 8: ncol=len(labels[id])
    else: ncol=7

    fig.legend(handles[id], labels[id], loc='lower center', bbox_to_anchor=(0.5, 0.0),
               ncol=ncol, fontsize=7, framealpha=0.85,
               columnspacing=0.5, handletextpad=0.5)
    
    plt.tight_layout(rect=rect)
    plt.subplots_adjust(wspace=0.17)

    if out is not None:
        ext = '.png' if png else '.eps'
        plt.savefig(out + name + '.pdf', dpi=500, transparent=False)

    plt.show()

def plot_RUL_LIST(tedas,name='Bearings2',title='Predição Granular de RUL',
                   bearings_id=None,w=cm(14), h=cm(12),
                   out=None,rect=[-0.15,0.035,1.02,1.02],png=True):

    nrow = len(tedas)
    # Se houver apenas um subplot, gridspec_kw pode causar um erro.
    # Removendo temporariamente o argumento para simplificar.
    # plt.subplots retorna um único objeto Axes se nrow=1.
    fig, axes = plt.subplots(nrow, 1, figsize=(w, h))

    # Converte 'axes' em um array 1D, se já não for.
    axes = np.ravel(axes)

    handles, labels=[],[]
    if bearings_id==None: bearings_id=[f'Bearing {i+1}' for i in range(nrow)]

    for i,teda in enumerate(tedas):
        if i==len(tedas)-1: xlabel=True
        else: xlabel=False
        handle, label = plot_RUL_ax(axes[i], tedas[i],name=bearings_id[i],
                                    title=False,xlabel=xlabel)
        handles.append(handle)
        labels.append(label)

    id = max(enumerate(labels), key=lambda x: len(x[1]))[0]

    plt.suptitle(title, fontsize=12)
    if len(labels[id])< 8: ncol=len(labels[id])
    else: ncol=7

    fig.legend(handles[id], labels[id], loc='lower center', bbox_to_anchor=(0.5, 0.0),
               ncol=6, fontsize=9, framealpha=0.85,
               columnspacing=0.5, handletextpad=0.5)
    
    plt.tight_layout(rect=rect)
    plt.subplots_adjust(hspace=0.35)

    if out is not None:
        ext = '.pdf' if png else '.eps'
        plt.savefig(out + name + '.pdf', dpi=500, transparent=True)

    plt.show()

def plot_TS(teda,startX=None,startY=None,endX=None,endY=None,
                anchor=None,w=cm(10),h=cm(5),out=None,name='Name',
                lw1=1.25,lw2=0.5,lw3=0.75,ftcks=7,flbl=8,fttl=8,flgnd=7,dotsize=2,
                loc='lower center',rect=[-0.03,-0.06,1.02,1.06],
                png=False,ncol=None,plt_L=True,plt_U=True,plt_P=True,plt_R=True):
    
    if startX==None:  startX=0
    if endX==None:  endX=len(teda.HIp)
    if startY==None:  startY=np.min(teda.HIpL)*0.95
    if endY==None:  endY=np.max(teda.HIpU)*1.05

    plt.figure(figsize=(w, h)) 
    if plt_R: plt.plot(teda.cycleP, teda.HI, linestyle='-',linewidth=lw1, color='Black', label="Real")
    if plt_P: plt.plot(teda.cycleP, teda.HIp, linestyle='--',linewidth=lw2, color='red', label="Predicted")
    if plt_L: plt.plot(teda.cycleP, teda.HIpL, linestyle='-',linewidth=lw3, color='green', label="Lower bound")
    if plt_U: plt.plot(teda.cycleP, teda.HIpU, linestyle='-',linewidth=lw3, color='blue', label="Upper bound")
    plt.xlim(startX, endX)
    plt.ylim(startY, endY)
    plt.xticks( fontsize=ftcks, color='black')
    plt.yticks( fontsize=ftcks, color='black')
    plt.xlabel("Cycle",fontsize=flbl)  # Nome do eixo X
    plt.ylabel("RUL/Cycle",fontsize=flbl)  # Nome do eixo Y
    plt.title(f'{name} - Time series prediction',fontsize=fttl)  # Define o título do gráfico
    plt.grid(True,linewidth=0.5)  # Adiciona grade ao gráfico
    plt.legend(fontsize=flgnd,framealpha=0.85,loc = loc,bbox_to_anchor=anchor, ncol=2,columnspacing=0.5)
    plt.tight_layout(rect=rect) 
    if out is not None:
        ext = '.png' if png else '.eps'
        plt.savefig(out + name + ext, dpi=500, transparent=True)
    plt.show()

def plot_TS_Metrics(teda,name='predictions', w=cm(14), h=cm(9),s=952,e=1020,
             lw1=1,lw2=1.25, ftcks=7,
            flbl=8, fttl=8, flgnd=7, m1=2, m2=5, m3=1.2,
                              png=True, out=None, 
                              rect=[-0.02, 0.05, 1, 1.03], title='Granular DSI and HI'):

    if png: ext = '.png'
    else: ext = '.eps'
    x=teda.cycleP
    HI=(teda.HI/10).copy()
    HIp=(teda.HIp/10).copy()
    ndei=teda.NDEI()
    yL=int(np.min(HI[s:e]))-5
    yU=int(np.max(HI[s:e]))+5
    xL= np.min(x[s:e])
    xU= np.max(x[s:e])

    fig = plt.figure(figsize=(w, h))
    gs = gridspec.GridSpec(3, 4, height_ratios=[1, 1, 1])  # mesma altura nas duas linhas

    # Gráfico 1: ocupa toda a primeira linha (todas as 4 colunas)
    ax1 = fig.add_subplot(gs[0, :])
    ax1.tick_params(labelsize=ftcks)
    ax1.plot(x, HI,color='blue', label="Real",linestyle='-',linewidth=lw1)
    ax1.plot(x, HIp,color='red', label="Predicted",linestyle=':',linewidth=lw2)
    ax1.plot([s,s],[yL,yU],color='black',linestyle='-',linewidth=lw1*1.5)
    ax1.plot([e,e],[yL,yU],color='black',linestyle='-',linewidth=lw1*1.5)
    ax1.plot([s,e],[yL,yL],color='black',linestyle='-',linewidth=lw1*1.5)
    ax1.plot([s,e],[yU,yU],color='black',linestyle='-',linewidth=lw1*1.5)
    ax1.set_xlim(0, x[-1])
    #ax1.set_ylim(15, 110)
    #ax1.set_xlabel('Time', fontsize=flbl)
    ax1.set_ylabel('Temperature (°C)', fontsize=flbl)
    ax1.set_title("Death Valley Temperature Time Series Prediction",fontsize=fttl)
    #ax1.legend(fontsize=flgnd, ncol=3)
    ax1.annotate('Zoom in',
            xy=(0.825, 1.15),                # canto superior direito
            xycoords='axes fraction',  # usa coordenadas normalizadas
            xytext=(-10, -10),         # desloca um pouco para dentro
            textcoords='offset points',
            fontsize=flgnd,
            color='black',
            ha='right', va='top',      # alinha o texto à direita e ao topo
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='black', alpha=0))
    ax1.grid(False)

    # Gráfico 2: ocupa 3 colunas da segunda linha (75%)
    ax2 = fig.add_subplot(gs[1, :])
    ax2.tick_params(labelsize=ftcks)
    ax2.plot(x[s:e], HI[s:e],color='blue', label="Real",linestyle='-',linewidth=lw1*1.35)
    ax2.plot(x[s:e], HIp[s:e],color='red', label="Predicted",linestyle='--',linewidth=lw1)
    ax2.set_xlim(x[s], x[e-1])
    ax2.set_ylim(yL, yU)
    #ax2.set_xlabel('Time', fontsize=flbl)
    ax2.set_ylabel('Temperature (°C)', fontsize=flbl)
    #ax2.set_title("Zoom in",fontsize=fttl)
    #ax2.legend(fontsize=flgnd, ncol=2)
    ax2.annotate('Zoom in',
            xy=(0.125, 1.1),                # canto superior direito
            xycoords='axes fraction',  # usa coordenadas normalizadas
            xytext=(-10, -10),         # desloca um pouco para dentro
            textcoords='offset points',
            fontsize=flgnd,
            color='black',
            ha='right', va='top',      # alinha o texto à direita e ao topo
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='black', alpha=1))
    ax2.grid(False)

    # Gráfico 3: ocupa 1 coluna restante da segunda linha (25%)
    ax3 = fig.add_subplot(gs[2, :])
    ax3.tick_params(labelsize=ftcks)
    ax3.plot(x, ndei, 'g',linewidth=lw1, label="NDEI")
    ax3.set_xlabel('Time', fontsize=flbl)
    ax3.set_ylabel('NDEI', fontsize=flbl)
    ax3.set_xlim(0, x[-1])
    #ax3.set_title("NDEI",fontsize=fttl)
    ax3.annotate(f'{round(ndei[-1],3)}',
            xy=(1.0125, 0.55),                # canto superior direito
            xycoords='axes fraction',  # usa coordenadas normalizadas
            xytext=(-10, -10),         # desloca um pouco para dentro
            textcoords='offset points',
            fontsize=flgnd,
            color='black',
            ha='right', va='top',      # alinha o texto à direita e ao topo
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='black', alpha=0))
    ax3.grid(False)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.0),
               ncol=2, fontsize=7, framealpha=0.85,
               columnspacing=0.5, handletextpad=0.5)
    #fig.legend(handles, labels, loc='lower center', ncol=len(labels), fontsize=flgnd, framealpha=0.85,columnspacing=0.7)
    #plt.suptitle(title, fontsize=10)
    plt.tight_layout(rect=rect)
    plt.subplots_adjust(wspace=0.7,hspace=0.5)

    if out is not None:
        plt.savefig(out + name + ext, dpi=500, transparent=False)

    plt.show()

def plot_DSI(teda, w=15, h=4,start=None,ftrs=None, out=None, title=None,
             mergeID=True,lnwdth=0.75, ftcks=7, flbl=9, fttl=8.5,
             dsix=0,dsiy=1,
             flgnd=7, anchor=None, m1=3, m2=4, m3=1, ncol=1):
    
    L,U = np.inf,-np.inf
    qtd = len(teda.c)
    DSIs = teda.DSIs[start:ftrs]
    series = [[[] for _ in range(qtd)] for i in range(len(DSIs)+1)]
    cmap = mpl.colormaps.get_cmap('tab20').resampled(qtd)
    colors = [cmap(i) for i in range(qtd)]
    #ChangePoints = teda.ChangePoint
    
    yticks = [i*0.25 for i in range(1,6)]+[0]
    merged_track = [(sorted(c.track, reverse=True)) for c in teda.c if len(c.track)>1]
    merged_track = [f'G{cloud[0]} = {cloud[1:]}' for cloud in merged_track]
    merged_track  = "; ".join(merged_track)
    if len(merged_track) == 0: merged_track = 'Merged Granules: None'
    else: merged_track = 'Merged Granules: ' + merged_track

    merged_clouds = []
    for cloud in teda.c:
        if len(cloud.track) > 1:
            merged_clouds.append(cloud.track)
    for i, array in enumerate(teda.cloud_activation):
        for ref in merged_clouds:
            if np.intersect1d(ref, array).size > 0:
                u = np.intersect1d(ref, array)
                u[:] = ref[0]
                teda.cloud_activation[i] = u

    clouds_ID = [cloud.ID for cloud in teda.c]
    names = [f'G{cloud_ID}' for cloud_ID in clouds_ID]

    for i, cloud in enumerate(teda.cloud_activation):
        for j, cloud_ID in enumerate(clouds_ID):
            if np.flip(cloud)[-1] == cloud_ID:
            #if (cloud)[-1] == cloud_ID:
                for k in range(len(series)-1):
                    series[k][j].append(DSIs[k][i])
                series[-1][j].append(i)
    
    fig = plt.figure(figsize=(w, h))
    fig.subplots_adjust(left=0.04, right=0.98, top=0.88, bottom=0.12,
                    wspace=0.12, hspace=0.15)
    
    gs = fig.add_gridspec(nrows=len(DSIs), ncols=2, width_ratios=[1, 2.5],
    wspace=0.125, hspace=0.15)
    
    ax1 = fig.add_subplot(gs[:, 0]) 
    axes = [fig.add_subplot(gs[i, 1]) for i in range(len(DSIs))]

    for i in range(len(series[0])):
        ax1.plot(series[dsix][i], series[dsiy][i], linestyle=' ', linewidth=lnwdth, marker='o'
                          , markersize=m1, label=names[i], color=colors[i])
        ax1.plot(teda.c[i].mean[0], teda.c[i].mean[1], linestyle=' '
                          , color='black', marker='x', markersize=m2)
    
    ax1.plot(teda.c[i].mean[0], teda.c[i].mean[1], linestyle=' '
                          , color='black', marker='x', markersize=m2, label = 'G centroid')

    ax1.set_xlabel(f"DSI-{dsix+1}", fontsize=flbl)
    ax1.set_ylabel(f"DSI-{dsiy+1}", fontsize=flbl)
    ax1.legend(fontsize=flgnd, framealpha=0.85, bbox_to_anchor=anchor, ncol=ncol)
    ax1.grid()
    for j,ax in enumerate(axes):
        #L,U = np.inf,-np.inf
        for i in range(len(series[0])):
            ax.plot(series[-1][i], series[j][i], linestyle=' ', marker='o',
                    markersize=m1, label=None, color=colors[i])
            
            if L>np.min(series[j][i]):
                L = np.min(series[j][i]) -0.15*np.min(series[j][i])
            else: L = L
            if U<np.max(series[j][i]):
                U = np.max(series[j][i])+ 0.05*np.max(series[j][i])
            else: U = U

            #yticks = list(np.linspace(L, U, 5))
            #ax.set_ylim(L, U)
            #ax.set_yticks(sorted(yticks))

            ax.set_ylabel(f"DSI-{j+1} Value", fontsize=flbl)
            ax.set_xlabel(f"Cycle", fontsize=flbl)
            #ax.set_yticks(sorted(yticks))
            
            if j< len(axes)-1: 
                ax.set_xlabel('')
                ax.tick_params(labelleft=False,labelsize=0.1,axis='x',colors='1',)
            ax.grid()
        #for cp in ChangePoints:
        #    ax.plot([cp[0],cp[0]],[L,U], linestyle='--')
        #    ax.plot([cp[1],cp[1]],[L,U], linestyle='--')

    fig.suptitle(title,y=0.95)
    if mergeID: fig.text(0.5, 0.1, merged_track, fontsize=10, ha='center', va='bottom', transform=fig.transFigure)
    if out is not None and title is not None:
        plt.savefig(out, dpi=500, transparent=False)
    
    plt.show()


def plot_DSI_plotly(teda, start=None, ftrs=None, title=None, 
                    dsix=0, dsiy=1, dsiz=2, opacity_sphere=0.15):
    
    # --- 1. Processamento de Dados (Lógica Original) ---
    qtd = len(teda.c)
    DSIs = teda.DSIs[start:ftrs]
    n_dsi = len(DSIs)
    
    # Reconstruindo a estrutura de séries (conforme seu código original)
    series = [[[] for _ in range(qtd)] for i in range(n_dsi + 1)]
    clouds_ID = [cloud.ID for cloud in teda.c]
    
    # Lógica de ativação e merge simplificada para o Plotly
    for i, cloud_act in enumerate(teda.cloud_activation):
        for j, cloud_ID in enumerate(clouds_ID):
            if np.flip(cloud_act)[-1] == cloud_ID:
                for k in range(n_dsi):
                    series[k][j].append(DSIs[k][i])
                series[-1][j].append(i) # Ciclos/Tempo

    # --- 2. Configuração do Layout de Subplots ---
    # Para muitos DSIs, o espaçamento vertical deve ser pequeno
    v_spacing = min(0.05, 1.25 / n_dsi)
    
    fig = make_subplots(
        rows=n_dsi, cols=2,
        column_widths=[0.8, 0.2],
        specs=[[{'type': 'scene', 'rowspan': n_dsi}, {'type': 'xy'}] if i == 0 else [None, {'type': 'xy'}] 
               for i in range(n_dsi)],
        subplot_titles=[None] + [f"DSI-{i+1} Evolution" for i in range(n_dsi)],
        vertical_spacing=v_spacing,
        horizontal_spacing=0.01
    )

    # Cores
    import plotly.express as px
    colors = px.colors.qualitative.T10

    # --- 3. Iteração por Nuvem (Granule) ---
    for i in range(qtd):
        name = f"G{clouds_ID[i]}"
        color = colors[i % len(colors)]
        center = teda.c[i].mean
        r = (teda.c[i].R) if hasattr(teda.c[i], 'R') else 0.1
        r2 = (teda.c[i].Dmax) if hasattr(teda.c[i], 'R') else 0.1
        #print(r,r2)
        # A. Gráfico 3D (Esquerda) - Pontos
        fig.add_trace(go.Scatter3d(
            x=series[dsix][i], y=series[dsiy][i], z=series[dsiz][i],
            mode='markers', name=name,
            marker=dict(size=3, color=color, opacity=0.7),
            legendgroup=name
        ), row=1, col=1)

        # B. Gráfico 3D (Esquerda) - Esfera de Volume
        u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
        xs = r * np.cos(u) * np.sin(v) + center[0]
        ys = r * np.sin(u) * np.sin(v) + center[1]
        zs = r * np.cos(v) + center[2]

        xs2 = r2 * np.cos(u) * np.sin(v) + center[0]
        ys2 = r2 * np.sin(u) * np.sin(v) + center[1]
        zs2 = r2 * np.cos(v) + center[2]

        fig.add_trace(go.Surface(
            x=xs, y=ys, z=zs,
            opacity=opacity_sphere,
            colorscale=[[0, color], [1, color]],
            showscale=False, name=f"{name} Volume",
            legendgroup=name, showlegend=False,
            hoverinfo='skip'
        ), row=1, col=1)

        '''fig.add_trace(go.Surface(
            x=xs2, y=ys2, z=zs2,
            opacity=opacity_sphere/2,
            colorscale=[[0, color], [1, color]],
            showscale=False, name=f"{name} Volume",
            legendgroup=name, showlegend=False,
            hoverinfo='skip'
        ), row=1, col=1)'''

        # C. Gráfico 3D (Esquerda) - Centroide
        fig.add_trace(go.Scatter3d(
            x=[center[0]], y=[center[1]], z=[center[2]],
            mode='markers', marker=dict(size=5, symbol='x', color='black'),
            showlegend=False, legendgroup=name, name=f"Centroid {name}"
        ), row=1, col=1)

        # D. Gráficos 2D (Direita) - Evolução Temporal
        for j in range(n_dsi):
            fig.add_trace(go.Scatter(
                x=series[-1][i], y=series[j][i],
                mode='markers', name=name,
                marker=dict(size=4, color=color),
                showlegend=False, legendgroup=name
            ), row=j+1, col=2)

    # --- 4. Ajustes de Layout e Eixos ---
    fig.update_layout(
        title_text=title,
        height=600,
        width=1500,
        showlegend=True,
        template="plotly_white",
        scene=dict(
            xaxis_title=f"DSI-{dsix+1}",
            yaxis_title=f"DSI-{dsiy+1}",
            zaxis_title=f"DSI-{dsiz+1}",
            aspectmode='cube'
        ),
        margin=dict(l=20, r=20, t=80, b=100)
    )

    # Adicionando anotação de Merged Granules (equivalente ao fig.text do Matplotlib)
    merged_text = "Nenhum Merge Detectado" # Exemplo, pode usar sua lógica original
    fig.add_annotation(
        text=merged_text,
        xref="paper", yref="paper",
        x=0.5, y=-0.05, showarrow=False,
        font=dict(size=10, color="gray")
    )

    fig.show()


def plot_DSI2(teda, w=15, h=4,ftrs=None, out=None, title=None,
             mergeID=True,lnwdth=0.75, ftcks=7, flbl=9, fttl=8.5,
             dsix=0,dsiy=1,
             flgnd=7, anchor=None, m1=3, m2=4, m3=1, ncol=1):
    if ftrs is None: ftrs = 2
    cmap = mpl.colormaps.get_cmap('tab20').resampled(len(teda.c))
    colors = [cmap(i) for i in range(len(teda.c))]

    #cmap = mpl.colormaps.get_cmap('tab20').resampled(10)
    #colors = [cmap(i) for i in range(10)]

    fig = plt.figure(figsize=(w, h))
    fig.subplots_adjust(left=0.04, right=0.98, top=0.88, bottom=0.12,
                    wspace=0.12, hspace=0.15)
    gs = fig.add_gridspec(nrows=ftrs, ncols=2, width_ratios=[1, 2.5],
    wspace=0.125, hspace=0.15)
    ax1 = fig.add_subplot(gs[:, 0]) 
    axes = [fig.add_subplot(gs[i, 1]) for i in range((ftrs))]

    for i,cloud in enumerate(teda.c):
        x = np.array(cloud.x).T[-2]
        y = np.array(cloud.x).T[-1]
        if len(cloud.track) == 1: lbl = f'G{cloud.ID}'
        else: lbl = f'G{cloud.ID}: {cloud.track[1:]}'
            
        ax1.plot(x,y, linestyle=' ', linewidth=lnwdth, marker='o'
                          , markersize=m1, label=lbl, color=colors[i])
        ax1.plot(cloud.mean[-2], cloud.mean[-1], linestyle=' '
                          , color='black', marker='x', markersize=m2)
    
    ax1.plot(cloud.mean[-2], cloud.mean[-1], linestyle=' '
                          , color='black', marker='x', markersize=m2, label = 'G centroid')

    ax1.set_xlabel(f"DSI-{dsix+1}", fontsize=flbl)
    ax1.set_ylabel(f"DSI-{dsiy+1}", fontsize=flbl)
    ax1.legend(fontsize=flgnd, framealpha=0.85, bbox_to_anchor=anchor, ncol=ncol)
    ax1.grid()
    for j,ax in enumerate(axes):
        L,U = np.inf,-np.inf
        for i, cloud in enumerate(teda.c):
            y = np.array(cloud.x).T[-ftrs+j]
            ax.plot(cloud.t, y, linestyle=' ', marker='o',
                    markersize=m1, label=None, color=colors[i])
            
            if L>np.min(y): L = np.min(y) - 1.15*np.min(y)
            if U<np.max(y): U = np.max(y) + 0.15*np.max(y)

        yticks = np.round(np.linspace(0, 1, 6), 2).tolist()[1:] + [0]
        ax.set_yticks(sorted(yticks))
        #ax.set_ylim(L-0.05*U, U+0.05*U)
        ax.set_ylabel(f"DSI-{j+1} Value", fontsize=flbl)
        ax.set_xlabel(f"Cycle", fontsize=flbl)
        
        if j< len(axes)-1: 
            ax.set_xlabel('')
            ax.tick_params(labelleft=False,labelsize=0.1,axis='x',colors='1',)
        ax.grid()


    fig.suptitle(title,y=0.95)
    if out is not None and title is not None:
        plt.savefig(out, dpi=500, transparent=False)
    
    plt.show()
    
def plot_DSI_3D2(teda, w=15, h=4,ftrs=None, out=None, title=None,
             mergeID=True,lnwdth=0.75, ftcks=7, flbl=9, fttl=8.5,
             dsix=0,dsiy=1,dsiz=2,
             flgnd=7, anchor=None, m1=3, m2=4, m3=1, ncol=1):
    if ftrs is None: ftrs = 2
    #cmap = mpl.colormaps.get_cmap('tab20').resampled(len(teda.c))
    #colors = [cmap(i) for i in range(len(teda.c))]

    cmap = mpl.colormaps.get_cmap('tab20').resampled(10)
    colors = [cmap(i) for i in range(10)]
    radii = [cloud.R for cloud in teda.c]

    fig = plt.figure(figsize=(w, h))
    fig.subplots_adjust(left=0.04, right=0.98, top=0.88, bottom=0.12,
                    wspace=0.12, hspace=0.15)
    gs = fig.add_gridspec(nrows=ftrs, ncols=2, width_ratios=[1, 2.5],
    wspace=0.125, hspace=0.15)
    ax1 = fig.add_subplot(gs[:, 0], projection='3d') 
    axes = [fig.add_subplot(gs[i, 1]) for i in range((ftrs))]

    for i,cloud in enumerate(teda.c):
        x = np.array(cloud.x).T[-3][5:]
        y = np.array(cloud.x).T[-2][5:]
        z = np.array(cloud.x).T[-1][5:]
        
        if len(cloud.track) == 1: lbl = f'G{cloud.ID}'
        else: lbl = f'G{cloud.ID}: {cloud.track[1:]}'
        
        ax1.scatter(x, y, z, 
                marker='o', s=m1*5, label=lbl, color=colors[i], alpha=0.4)
        ax1.plot(cloud.mean[-3], cloud.mean[-2], cloud.mean[-1], linestyle=' '
                          , color='black', marker='x', markersize=m2)
        
        center = cloud.mean
        ax1.scatter(center[-3], center[-2], center[-1], 
                    color='black', marker='x', s=m2*10)
        
        if radii is not None :
            r = radii[i]
            
            # Criar a malha esférica (u: longitude, v: latitude)
            u = np.linspace(0, 2 * np.pi, 20)
            v = np.linspace(0, np.pi, 20)
            
            # Coordenadas paramétricas da esfera
            x = r * np.outer(np.cos(u), np.sin(v)) + center[0]
            y = r * np.outer(np.sin(u), np.sin(v)) + center[1]
            z = r * np.outer(np.ones(np.size(u)), np.cos(v)) + center[2]

            # Plotar a superfície transparente
            ax1.plot_surface(x, y, z, color=colors[i], alpha=0.1, 
                            linewidth=0, antialiased=True)
            
            ax1.plot_wireframe(x, y, z, color=colors[i], alpha=0.5, linewidth=0.5)

    
    ax1.scatter([], [], [], color='black', marker='x', s=m2*10, label='G centroid')
    
    ax1.set_xlabel(f"DSI-{dsix+1}", fontsize=flbl)
    ax1.set_ylabel(f"DSI-{dsiy+1}", fontsize=flbl)
    ax1.set_zlabel(f"DSI-{dsiz+1}", fontsize=flbl)
    ax1.legend(fontsize=flgnd, framealpha=0.85, bbox_to_anchor=anchor, ncol=ncol)
    ax1.grid()
    for j,ax in enumerate(axes):
        L,U = np.inf,-np.inf
        for i, cloud in enumerate(teda.c):
            y = np.array(cloud.x).T[-ftrs+j]
            ax.plot(cloud.t, y, linestyle=' ', marker='o',
                    markersize=m1, label=None, color=colors[i])
            
            if L>np.min(y): L = np.min(y) - 1.15*np.min(y)
            if U<np.max(y): U = np.max(y) + 0.15*np.max(y)

        yticks = np.round(np.linspace(0, 1, 6), 2).tolist()[1:] + [0]
        ax.set_yticks(sorted(yticks))
        ax.set_ylim(L-0.05*U, U+0.05*U)
        ax.set_ylabel(f"DSI-{j+1} Value", fontsize=flbl)
        ax.set_xlabel(f"Cycle", fontsize=flbl)
        
        if j< len(axes)-1: 
            ax.set_xlabel('')
            ax.tick_params(labelleft=False,labelsize=0.1,axis='x',colors='1',)
        ax.grid()


    fig.suptitle(title,y=0.95)
    if out is not None and title is not None:
        plt.savefig(out, dpi=500, transparent=False)
    
    plt.show()

def PlotRulPLY(teda, language='pt',
                  out=None, w=600, h=300):
    
    if language == 'pt':
        title='Predição de RUL'
        yAxisTitle='RUL/Ciclo'
        xAxisTitle='Ciclo'

    else:
        title='RUL Prediction'
        yAxisTitle='RUL/Cycle'
        xAxisTitle='Cycle'

    names = ['RUL-R','RUL-P','RUL-L','RUL-U']
    y=[teda.rulR,teda.rulP,teda.rulL,teda.rulU]
    x = [[i for i in range(len(y[j]))] for j in range(len(y))]
    line_modes = ['lines', 'markers']
    fig = make_subplots(rows=1, cols=1)
    
    if names is None:
        names = [f'Série {i+1}' for i in range(len(y))]
    
    markers = [0] * len(y) # Padrão para todos como 'lines'

    for x, y, name, m_idx in zip(x, y, names, markers):
        mode = line_modes[m_idx] if m_idx < len(line_modes) else 'lines'
        fig.add_trace(go.Scatter(x=x, y=y, name=name, mode=mode),row=1, col=1)

    fig.update_layout(width=w, height=h, title=title,template='plotly_white')
    fig.update_yaxes(title_text=yAxisTitle, row=1, col=1,)
    fig.update_xaxes(title_text=xAxisTitle, row=1, col=1,)
    if out is not None and title is not None:
        fig.update_layout(paper_bgcolor='rgba(255, 255, 255, 1)',
            plot_bgcolor='rgba(255, 255, 255, 1)')
        fig.write_image(out, scale=5)
    fig.show()

def PlotRulPLT(teda, language='pt',
                  out=None, w=6, h=3):
    
    if language == 'pt':
        title='Predição de RUL'
        yAxisTitle='RUL/Ciclo'
        xAxisTitle='Ciclo'

    else:
        title='RUL Prediction'
        yAxisTitle='RUL/Cycle'
        xAxisTitle='Cycle'

    names = ['RUL-R','RUL-P','RUL-L','RUL-U']
    yS = [teda.rulR,teda.rulP,teda.rulL,teda.rulU]
    xS = [[i for i in range(len(yS[j]))] for j in range(len(yS))]
    
    fig, ax = plt.subplots(figsize=(w, h))

    for x, y, name in zip(xS, yS, names):
    
        ax.plot(x, y, label=name, linestyle='-', linewidth=1.5)

    ax.set_title(title)
    ax.set_xlabel(xAxisTitle)
    ax.set_ylabel(yAxisTitle)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(frameon=True, fontsize='small')
    plt.tight_layout()
    if out is not None and title is not None:
        plt.savefig(out, dpi=500, transparent=False)
    plt.show()

def PlotDSI_2D_PLT(teda, w=15, h=4,ftrs=None, out=None,
             lnwdth=0.75,language='pt', ftcks=7, flbl=9, fttl=8.5,
             flgnd=7, anchor=None, m1=3, m2=4, m3=1, ncol=1):
    if ftrs is None: ftrs = 2

    if language == 'pt':
        title=['Granulação Espacial do IED','Granulação Temporal do IED','Predição de RUL']
        yAxisTitle=['IED','IED/Ciclo','RUL/Ciclo']
        xAxisTitle=['IED','Ciclo','Ciclo']

    else:
        title=['IEDs Spatial Granulation','IEDs Temporal Granulation','RUL Prediction']
        yAxisTitle=['DSI','DSI/Cycle','RUL/Cycle']
        xAxisTitle=['DSI','Cycle','Cycle']

    cmap = mpl.colormaps.get_cmap('seismic').resampled(len(teda.c))
    colors = [cmap(i) for i in range(1+len(teda.c))]
    colors2 = ['black', 'blue', 'blue', 'blue']
    linestyles = ['-', '-', '--', '--']
    names = ['RUL-R','RUL-P',None,None]
    yS = [teda.rulR,teda.rulP,teda.rulL,teda.rulU]
    xS = [[i for i in range(len(yS[j]))] for j in range(len(yS))]

    fig = plt.figure(figsize=(w, h))
    fig.subplots_adjust(left=0.04, right=0.98, top=0.88, bottom=0.12,
                    wspace=0.12, hspace=0.15)
    gs = fig.add_gridspec(nrows=ftrs, ncols=3, width_ratios=[0.65, 1, 1],
    wspace=0.15, hspace=0.15)
    ax1 = fig.add_subplot(gs[:, 0]) 
    ax2 = [fig.add_subplot(gs[i, 1]) for i in range((ftrs))]
    ax3 = fig.add_subplot(gs[:, 2])

    for i,cloud in enumerate(teda.c):
        x = np.array(cloud.x).T[-2]
        y = np.array(cloud.x).T[-1]
        if len(cloud.track) == 1: lbl = f'G{cloud.ID}'
        else: lbl = f'G{cloud.ID}: {cloud.track[1:]}'
            
        ax1.plot(x,y, linestyle=' ', linewidth=lnwdth, marker='o'
                          , markersize=m1, label=lbl, color=colors[i])
        ax1.plot(cloud.mean[-2], cloud.mean[-1], linestyle=' '
                          , color='black', marker='x', markersize=m2)
    
    ax1.plot(cloud.mean[-2], cloud.mean[-1], linestyle=' '
                          , color='black', marker='x', markersize=m2, label = 'G centroid')

    ax1.set_title(title[0])
    ax1.set_xlabel(xAxisTitle[0], fontsize=flbl)
    ax1.set_ylabel(yAxisTitle[0], fontsize=flbl)
    ax1.legend(fontsize=flgnd, framealpha=0.85, bbox_to_anchor=anchor, ncol=ncol)
    ax1.grid()
    for j,ax in enumerate(ax2):
        L,U = np.inf,-np.inf
        for i, cloud in enumerate(teda.c):
            y = np.array(cloud.x).T[-ftrs+j]
            ax.plot(cloud.t, y, linestyle=' ', marker='o',
                    markersize=m1, label=None, color=colors[i])
            
            if L>np.min(y): L = np.min(y) - 1.15*np.min(y)
            if U<np.max(y): U = np.max(y) + 0.15*np.max(y)

        yticks = np.round(np.linspace(0, 1, 6), 2).tolist()[1:] + [0]
        ax.set_yticks(sorted(yticks))
        #ax.set_ylim(L-0.05*U, U+0.05*U)
        ax.set_xlabel(xAxisTitle[1], fontsize=flbl)
        ax.set_ylabel(yAxisTitle[1], fontsize=flbl)
        
        if j< len(ax2)-1: 
            ax.set_xlabel('')
            ax.tick_params(labelleft=False,labelsize=0.1,axis='x',colors='1',)
        if j==0: ax.set_title(title[1])
        ax.grid()
        
    for x, y, name, color, linestyle in zip(xS, yS, names, colors2, linestyles):
    
        ax3.plot(x, y, label=name, linestyle=linestyle, linewidth=1.5, color=color)

    ax3.set_title(title[2])
    ax3.set_xlabel(xAxisTitle[2], fontsize=flbl)
    ax3.set_ylabel(yAxisTitle[2], fontsize=flbl)
    ax3.grid(True, linestyle='--', alpha=0.6)
    ax3.legend(frameon=True, fontsize='small')

    if out is not None and title is not None:
        plt.savefig(out, dpi=500, transparent=False)
    
    plt.show()

'''def PlotDSI_3D_PLT(teda, w=15, h=4,yi=None,yf=None,xi=None,xf=None,ftrs=3, out=None, language='pt',
             mergeID=False,lnwdth=0.75, ftcks=7, flbl=9, fttl=8.5,
             flgnd=7, loc=None,anchor=None, m1=4, m2=3, m3=4, ncol=1):
    
    if language == 'pt':
        title=['Granulação Espacial do IED','Granulação Temporal do IED','Predição de RUL']
        yAxisTitle=['IED-X','IED/Ciclo','RUL/Ciclo']
        xAxisTitle=['IED-Y','Ciclo','Ciclo']
        zAxisTitle=['IED-Z','IED/Ciclo','RUL/Ciclo']
        glabel = 'Centro-G'

    else:
        title=['IEDs Spatial Granulation','IEDs Temporal Granulation','RUL Prediction']
        yAxisTitle=['DSI-X','DSI/Cycle','RUL/Cycle']
        xAxisTitle=['DSI-Y','Cycle','Cycle']
        zAxisTitle=['DSI-Z','DSI/Cycle','RUL/Cycle']
        glabel = 'G-Center'

    L,U = np.inf,-np.inf
    
    cmap = mpl.colormaps.get_cmap('seismic').resampled(len(teda.c))
    colors = (np.array([cmap(i) for i in range(1+len(teda.c))]))
    colors2 = ['black', 'blue', 'blue', 'blue']
    linestyles = ['-', '-', '--', '--']
    names = ['RUL-R','RUL-P',None,None]
    yS = [teda.rulR,teda.rulP,teda.rulL,teda.rulU]
    xS = teda.t
    radii = [cloud.Rmax for cloud in teda.c]
    yticks = [i*0.25 for i in range(1,6)]+[0]
    merged_track = [(sorted(c.track, reverse=True)) for c in teda.c if len(c.track)>1]
    merged_track = [f'G{cloud[0]} = {cloud[1:]}' for cloud in merged_track]
    merged_track  = "; ".join(merged_track)
    if len(merged_track) == 0: merged_track = 'Merged Granules: None'
    else: merged_track = 'Merged Granules: ' + merged_track

    merged_clouds = []
    for cloud in teda.c:
        if len(cloud.track) > 1:
            merged_clouds.append(cloud.track)

    fig = plt.figure(figsize=(w, h))
    fig.subplots_adjust(left=0.04, right=0.98, top=0.88, bottom=0.12,
                    wspace=0.12, hspace=0.5)
    
    gs = fig.add_gridspec(nrows=ftrs, ncols=3, width_ratios=[1, 1, 1.5],
                            wspace=0.25, hspace=0.15)
    ax1 = fig.add_subplot(gs[:, 0], projection='3d') 
    ax2 = [fig.add_subplot(gs[i, 1]) for i in range((ftrs))]
    ax3 = fig.add_subplot(gs[:, 2])

    for i, cloud in enumerate(teda.c):
        for x in cloud.x:
            x = x[-3:]
            ax1.scatter(x[0], x[1], x[2], 
                color=colors[i], alpha=0.5, marker='o', s=m1*3)

        center = cloud.mean[-3:]
        ax1.scatter([], [], [],label=f'G{cloud.ID}',
                    color=colors[i], marker='o', s=m2*5)
        ax1.scatter(center[0], center[1], center[2],
                    color='red', marker='x', s=m1*25,linewidths=2.5)

        if radii is not None :
            r = radii[i]
            u = np.linspace(0, 2 * np.pi, 20)
            v = np.linspace(0, np.pi, 20)
            x = r * np.outer(np.cos(u), np.sin(v)) + center[0]
            y = r * np.outer(np.sin(u), np.sin(v)) + center[1]
            z = r * np.outer(np.ones(np.size(u)), np.cos(v)) + center[2]
            ax1.plot_surface(x, y, z, color=colors[i], alpha=0.15, 
                            linewidth=0, antialiased=True)
            ax1.plot_wireframe(x, y, z, color=colors[i], alpha=0.4, linewidth=0.4)
    
    
    ax1.scatter([], [], [], color='red', marker='x', s=m2*10, label=glabel)
    ax1.set_title(title[0])
    ax1.set_xlabel(xAxisTitle[0], fontsize=flbl)
    ax1.set_ylabel(yAxisTitle[0], fontsize=flbl)
    ax1.set_zlabel(zAxisTitle[0], fontsize=flbl)
    ax1.legend(fontsize=flgnd, facecolor="#d9d9d9", framealpha=1,loc=loc,bbox_to_anchor=anchor, ncol=ncol)
    #ax1.set_facecolor("#727272")  # Dark gray background
    # Set pane colors to a light gray shade
    ax1.w_xaxis.set_pane_color((0.85, 0.85, 0.85, 1.0))
    ax1.w_yaxis.set_pane_color((0.85, 0.85, 0.85, 1.0))
    ax1.w_zaxis.set_pane_color((0.85, 0.85, 0.85, 1.0))
    ax1.grid(color='gray', linestyle='--', linewidth=0.5)

    for j,ax in enumerate(ax2):
        L,U = np.inf,-np.inf
        for i, cloud in enumerate(teda.c):
            y = np.array(cloud.x).T[-ftrs+j]
            ax.plot(cloud.t, y, linestyle=' ', marker='o',
                    markersize=m2, label=None, color=colors[i])
            
            if L>np.min(y): L = np.min(y) - 1.15*np.min(y)
            if U<np.max(y): U = np.max(y) + 0.15*np.max(y)

        yticks = np.round(np.linspace(0, 1, 6), 2).tolist()[1:] + [0]
        ax.set_yticks(sorted(yticks))
        #ax.set_ylim(L-0.05*U, U+0.05*U)
        ax.set_xlabel(xAxisTitle[1], fontsize=flbl)
        ax.set_ylabel(yAxisTitle[1], fontsize=flbl)
        
        if j< len(ax2)-1: 
            ax.set_xlabel('')
            ax.tick_params(labelleft=False,labelsize=0.1,axis='x',colors='1',)
        if j==0: ax.set_title(title[1])
        ax.set_facecolor("#d9d9d9") 
        ax.grid()

    for y, name, color, linestyle in zip(yS, names, colors2, linestyles):
        ax3.plot(xS, y, label=name, linestyle=linestyle, linewidth=1.5, color=color)
    
    for i, cloud in enumerate(teda.c):
        ax3.plot(cloud.t2,cloud.rulM, linestyle=' ', marker='o', markersize=m3, color=colors[i], label=None)
        #ax3.plot(cloud.t2,cloud.rulM, linestyle=' ', marker='o', markersize=m1, color=colors[i], label=None)

    ax3.set_title(title[2])
    ax3.set_xlabel(xAxisTitle[2], fontsize=flbl)
    ax3.set_ylabel(yAxisTitle[2], fontsize=flbl)
    ax3.set_xlim(xi, xf)
    ax3.set_ylim(yi, yf)
    ax3.grid(True, linestyle='--', alpha=0.6)
    ax3.legend(frameon=True, fontsize='small')

    if mergeID: fig.text(0.5, 0.1, merged_track, fontsize=10, ha='center', va='bottom', transform=fig.transFigure)
    if out is not None and title is not None:
        plt.savefig(out, dpi=500, transparent=False)
    
    plt.show()'''


# ----------------------------------------------------------------------------------------------------------------------
# Escala comum dos modos 'plt' (matplotlib) e 'ply' (plotly) de PlotSimulation
#   - w, h em POLEGADAS nos dois modos (como figsize do matplotlib); 'ply' usa w*SCREEN_DPI x h*SCREEN_DPI px.
#   - tamanhos de marcadores, linhas e fontes definidos em pontos (pt, 1/72 pol) em _PlotSizes; 'ply' converte
#     pt -> px com SCREEN_DPI/72. Os marcadores somam a borda de 1 pt que o matplotlib desenha (lines.markeredgewidth).
#   - 'plt' é exibido no notebook com exatamente w*SCREEN_DPI px de largura (sem o corte 'tight' do backend inline),
#     logo as duas figuras têm o mesmo tamanho na tela. Tamanhos absolutos: mudar w ou h não altera os marcadores.
# SCREEN_DPI = 100 é o figure.dpi padrão do matplotlib; altere aqui (TedaGraphs.SCREEN_DPI) para ampliar/reduzir tudo.
# ----------------------------------------------------------------------------------------------------------------------
SCREEN_DPI = 100
MARKER_EDGE_PT = 1.0

def _px(pt):
    '''Pontos (matplotlib) -> pixels (plotly).'''
    return pt * SCREEN_DPI / 72

def _mpx(ms, edge=MARKER_EDGE_PT):
    '''Diâmetro visível (px) de um marcador do matplotlib com markersize ms (pt) e borda edge (pt).'''
    return _px(ms + edge)

def _spx(s, edge=MARKER_EDGE_PT):
    '''Diâmetro visível (px) de um marcador de scatter do matplotlib com área s (pt^2) e borda edge (pt).'''
    return _px(np.sqrt(s) + edge)

def _PlotSizes(m1, m2, m3):
    '''Tamanhos em pt (matplotlib) usados pelos dois modos. ms = markersize, s = área de scatter, lw = linewidth.'''
    return dict(
        pt3d_s=m1*3, leg3d_s=m2*5, center_s=m1*25, center_lw=0.5, center_leg_lw=0.75, axes3d_lw=0.5, wire_lw=0.4,
        dsi_ms=m2,
        rul_lw=[0.5, 1.25, 1.25, 1.25], rulP_ms=m3*1.35, tol_lw=0.5, gran_ms=m3,
        hiR_lw=1.5, hiP_lw=1.25, hiP_ms=m3, hiLU_lw=1.25,
        wape_lw=1.25, grid_lw=0.8, axes_lw=0.8,
        font=10.0, font_small=10.0/1.2, font_title=12.0)

def _DSIScale(teda, ftrs, h=4):
    '''Escala comum dos gráficos de granulação temporal do IED (todos os ftrs atributos, todos os grânulos):
    L = ymin - 0.15*(ymax - ymin) (folga proporcional abaixo do menor valor) e U = máximo global de
    (max(y) + 0.15*max(y)), com y = valores de cada atributo em cada grânulo; os dados ficam sempre dentro de [L, U]. ticks: até 4 valores "redondos" em [L, U]
    (mesmas linhas de grade nos modos 'plt' e 'ply').'''
    from matplotlib.ticker import MaxNLocator
    Us, lo, hi = [], np.inf, -np.inf
    for cloud in teda.c:
        if cloud.ID == 'GM' or len(cloud.x) == 0: continue
        X = np.array(cloud.x)
        for j in range(ftrs):
            y = X.T[-ftrs+j]
            Us.append(np.max(y) + 0.15*np.max(y))
            lo, hi = min(lo, np.min(y)), max(hi, np.max(y))
    if not Us: return 0.0, 1.0, np.array([0.0, 0.5, 1.0])
    U = max(max(Us), hi)
    L = lo - 0.15 * (hi - lo)
    if not U > L: L, U = L - 0.5, U + 0.5
    sub_h = h * SCREEN_DPI * 0.8 / ftrs                     # altura aproximada de cada gráfico (px)
    nbins = int(np.clip(sub_h // (2.5 * _px(10/1.2)), 1, 5))   # rótulos 'small' separados por >= 2.5 alturas
    ticks = MaxNLocator(nbins=nbins, steps=[1, 2, 2.5, 5, 10]).tick_values(L, U)
    ticks = ticks[(ticks >= L - 1e-12) & (ticks <= U + 1e-12)]
    return float(L), float(U), ticks

# Paleta categórica por ID (gcolor='id'): 19 cores de contraste máximo de Kelly (1965), sem branco, preto e cinza,
# na ordem original (cores consecutivas bem distintas: grânulos criados próximos no tempo, que costumam coexistir num
# gráfico, ficam com cores diferentes); repete a cada 19 IDs
_ID_PALETTE = [mpl.colors.to_rgb(c) for c in (
    '#FFB300', '#803E75', '#FF6800', '#A6BDD7', '#C10020', '#CEA262', '#007D34', '#F6768E', '#00538A', '#FF7A5C',
    '#53377A', '#FF8E00', '#B32851', '#F4C800', '#7F180D', '#93AA00', '#593315', '#F13A13', '#232C16')]

def _GranuleColors(teda, fmt='rgba', gcolor='index'):
    '''Cores dos grânulos de teda.c, na mesma ordem.
    gcolor: 'index' -> mapa 'plasma' distribuído pelos grânulos do gráfico (esquema original: cores bem separadas,
                       mas a cor de um grânulo depende de quantos grânulos o gráfico tem);
            'id'    -> cor do próprio grânulo (DataCloud_V8.color, atribuída na criação pelo ID e herdada do
                       grânulo mais antigo nas fusões): mesma cor em todos os gráficos. Grânulos de versões
                       anteriores (sem o atributo color) usam a paleta de Kelly pelo ID, como antes.
    fmt: 'rgba' (tuplas 0-1, matplotlib) ou 'css' ('rgb(r, g, b)', plotly). GM é sempre preto.'''
    n = len(teda.c)
    if gcolor == 'index':
        cmap = mpl.colormaps.get_cmap('plasma').resampled(max(n, 1))
        cols = [tuple(cmap(i)) for i in range(n)]
    elif gcolor == 'id':
        cols = [tuple(getattr(c, 'color', None)) if getattr(c, 'color', None) is not None else
                (tuple(_ID_PALETTE[(int(c.ID) - 1) % len(_ID_PALETTE)]) + (1.0,) if c.ID != 'GM' else None)
                for c in teda.c]
    else:
        raise ValueError("gcolor deve ser 'index' ou 'id'.")
    cols = [(0.0, 0.0, 0.0, 1.0) if c.ID == 'GM' else tuple(col)[:3] + (1.0,) for c, col in zip(teda.c, cols)]
    if fmt == 'css':
        return [f'rgb({int(round(255*r))}, {int(round(255*g))}, {int(round(255*b))})' for r, g, b, _ in cols]
    return np.array(cols)

def _TickText(v):
    return f'{v:.10g}' if abs(v) > 1e-12 else '0'

def _FitInside(fig, pad=0.03):
    '''Aumenta as margens (subplots_adjust) até que todo o conteúdo (rótulos, legendas fora dos eixos) caiba na
    figura de tamanho fixo w x h: substitui o corte 'tight', que mudaria o tamanho exibido. pad em polegadas.'''
    eng = fig.get_layout_engine()
    if eng is not None and 'Constrained' in type(eng).__name__:
        import warnings
        with warnings.catch_warnings(record=True) as ww:
            warnings.simplefilter('always')
            fig.canvas.draw()
        if any('collapsed' in str(x.message) for x in ww):
            W = fig.get_figwidth()
            print(f'Aviso (PlotSimulation): a figura ({W:.1f} x {fig.get_figheight():.1f} pol nas colunas visíveis) é pequena '
                  f'demais para os textos (tamanhos fixos em pt): rótulos podem se sobrepor. Aumente w e/ou h, '
                  f'oculte colunas (HideCol) ou reduza SCREEN_DPI.')
        return
    W, H = fig.get_size_inches()
    for _ in range(3):
        renderer = fig.canvas.get_renderer()
        bb = fig.get_tightbbox(renderer)                     # polegadas
        lo, bo = max(0, -bb.x0 + pad), max(0, -bb.y0 + pad)
        ro, to = max(0, bb.x1 - W + pad), max(0, bb.y1 - H + pad)
        if max(lo, bo, ro, to) <= pad / 2: break
        sp = fig.subplotpars
        fig.subplots_adjust(left=sp.left + lo / W, bottom=sp.bottom + bo / H,
                            right=sp.right - ro / W, top=sp.top - to / H)

def _ShowPLT(fig):
    '''Exibe a figura do matplotlib. No notebook (backend inline): PNG com largura exata w*SCREEN_DPI px (sem corte
    'tight'), igual à largura da figura plotly; fora do notebook: plt.show().'''
    inline = False
    try:
        from IPython import get_ipython
        inline = get_ipython() is not None and 'inline' in mpl.get_backend().lower()
    except Exception:
        pass
    if not inline:
        plt.show()
        return
    import io
    from IPython.display import Image, display
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=2*SCREEN_DPI, bbox_inches=None)     # 2x: nítido em telas de alta densidade
    plt.close(fig)
    display(Image(data=buf.getvalue(), width=int(round(fig.get_figwidth() * SCREEN_DPI))))


def PlotDSI_3D_PLY(teda, uncertainty=0.25, w=None, h=None,
                   yi=None, yf=None, yi2=None, yf2=None,
                   xi=None, xf=None, ftrs=3, out=None, language='en',
                   mergeID=False, m1=4, m2=3, m3=1, ncol=4, HideCol=None, dsi_mode='last3', gcolor='index'):
    '''
    dsi_mode: tratamento de DSI com 4 ou mais atributos (RS com 4+ colunas)
        'last3': coluna 1 (granulação espacial 3D) usa apenas os 3 últimos atributos do DSI
                 (projeção dos centros, pontos e hiperesferas nesses 3 eixos; raio inalterado)
        'hide' : oculta a coluna 1
    A coluna 2 mostra os ftrs últimos atributos (ftrs limitado à dimensão do DSI).
    '''
    if w is None: w = 15            # polegadas, como no modo 'plt' (convertido para px no layout)
    if h is None: h = 4
    S = _PlotSizes(m1, m2, m3)      # tamanhos em pt (mesmos do modo 'plt'), convertidos para px abaixo
    
    if language == 'pt':
        title=['Granulação Espacial do IED','Granulação Temporal do IED','Predições de RUL e HI']
        yAxisTitle=['IED-X','IED/Ciclo','RUL/Ciclo','IS/Ciclo','WAPE/Ciclo','WAPE/Ciclo']
        xAxisTitle=['IED-Y','Ciclo','Ciclo','Ciclo','Ciclo','Ciclo']
        zAxisTitle=['IED-Z','IED/Ciclo','RUL/Ciclo']
        title_rul, title_hi, title_wape = ['Predição de RUL',' Predição de IS', 'WAPE das Predições']
        wapes = ['WAPE-RUL','WAPE-IS']
        names = ['VUR-R','VUR-P',None,None]
        Tolerance = f'Tol-{int(uncertainty*100)}%'
        Uncertainty = f'Incerteza'
        glabel = 'Centro-G'

    else:
        title=['DSI Spatial Granulation','DSI Temporal Granulation','RUL and HI Predictions']
        yAxisTitle=['DSI-X','DSI/Cycle','RUL/Cycle','HI/Cycle','WAPE/Cycle','WAPE/Cycle']
        xAxisTitle=['DSI-Y','Cycle','Cycle','Cycle','Cycle','Cycle']
        zAxisTitle=['DSI-Z','DSI/Cycle','RUL/Cycle']
        title_rul, title_hi, title_wape = ['RUL Prediction',' HI Prediction', 'Prediction WAPE']
        wapes = ['WAPE-RUL','WAPE-HI']
        names = ['RUL-R','RUL-P',None,None]
        Tolerance = f'Tol-{int(uncertainty*100)}%'
        Uncertainty = f'Uncertainty'
        glabel = 'G-Center'
    uL, uU = 1-uncertainty,1+uncertainty

    # DSI com 4+ atributos: 3D com os 3 últimos (rótulos com o índice do atributo) ou coluna 1 oculta
    dim = len(np.asarray(teda.c[0].mean))
    ftrs = min(ftrs, dim)
    if dsi_mode not in ('last3', 'hide'): raise ValueError("dsi_mode deve ser 'last3' ou 'hide'.")
    if dim > 3:
        if dsi_mode == 'hide': HideCol = list(HideCol or []) + [1]
        pfx = 'IED' if language == 'pt' else 'DSI'
        xAxisTitle[0], yAxisTitle[0], zAxisTitle[0] = f'{pfx}-{dim-2}', f'{pfx}-{dim-1}', f'{pfx}-{dim}'

    # Cores: 'plasma' amostrada por grânulo (equivalente ao cmap.resampled do PLT)
    colors = _GranuleColors(teda, 'css', gcolor)   # 'index' (plasma pela posição) ou 'id' (cor fixa por grânulo)
    black, gray, gridc = 'rgb(0, 0, 0)', '#d9d9d9', '#b0b0b0'
    cyan = 'rgba(0, 191, 191, 0.3)'
    colors2 = ['black', 'blue', 'blue', 'blue']
    dashes = ['solid', 'solid', 'dash', 'dash']
    lnwdths = [_px(v) for v in S['rul_lw']]
    mrkrs = [None, 'circle', None, None]

    xS = np.asarray(teda.t)
    yS = [np.asarray(y) for y in (teda.rulR, teda.rulP, teda.rulL, teda.rulU)]
    rulR, rulL, rulU = yS[0], yS[2], yS[3]
    hiR, hiP, hiL, hiU = [np.asarray(y) for y in (teda.hiR, teda.hiP, teda.hiL, teda.hiU)]
    radii = [cloud.R for cloud in teda.c]

    merged_track = [(sorted(c.track, reverse=True)) for c in teda.c if len(c.track)>1]
    merged_track = [f'G{cloud[0]} = {cloud[1:]}' for cloud in merged_track]
    merged_track  = "; ".join(merged_track)
    if len(merged_track) == 0: merged_track = 'Merged Granules: None'
    else: merged_track = 'Merged Granules: ' + merged_track

    # Colunas visíveis (1: 3D, 2: IED temporal, 3: RUL/HI, 4: WAPE)
    ratios = {1: 1, 2: 0.7, 3: 1, 4: 0.5}
    show = [c for c in ratios if c not in (HideCol or [])]
    if len(show) == 0: return
    gc = {c: k+1 for k, c in enumerate(show)}
    w = w * sum(ratios[c] for c in show) / sum(ratios.values())

    # --- Grid: 2*ftrs linhas x colunas visíveis ---
    # Col 1: 3D (todas as linhas) | Col 2: ftrs subplots (2 linhas cada)
    # Col 3: RUL / HI (ftrs linhas cada) | Col 4: WAPE-RUL / WAPE-HI (ftrs linhas cada)
    rows = 2*ftrs
    cell = {1: lambda r: {"type": "scene", "rowspan": rows} if r == 0 else None,
            2: lambda r: {"type": "xy", "rowspan": 2} if r % 2 == 0 else None,
            3: lambda r: {"type": "xy", "rowspan": ftrs} if r % ftrs == 0 else None,
            4: lambda r: {"type": "xy", "rowspan": ftrs} if r % ftrs == 0 else None}
    specs = [[cell[c](r) for c in show] for r in range(rows)]
    titles = {1: title[0], 2: title[1], 3: title[-1], 4: title_wape}

    # Espaços em px calculados a partir das fontes (não de frações fixas): o título do eixo y e os rótulos dos
    # ticks de cada gráfico cabem entre ele e a coluna à esquerda; rótulos de ticks de gráficos empilhados não se tocam
    W_px, H_px = w * SCREEN_DPI, h * SCREEN_DPI
    f_tick, f_lab, f_tit = _px(S['font']), _px(S['font_small']), _px(S['font_title'])   # ticks 10 pt, títulos 'small'
    gap_x = 5 * 0.62 * f_tick + 1.3 * f_lab + 14            # até 5 caracteres de tick + título do eixo + folga
    gap_y = 1.2 * f_tick                                     # meia altura de tick de cada lado
    m_l = int(round(20 if 1 in show else gap_x))
    m_r = 15
    m_t = int(round(1.6 * f_tit + 12))
    m_b = int(round(1.4 * f_tick + 1.4 * f_lab + 12 + (2 * _px(S['font']) if mergeID else 0)))
    plot_w, plot_h = max(W_px - m_l - m_r, 1), max(H_px - m_t - m_b, 1)
    hs = min(gap_x / plot_w, 0.9 / max(len(show) - 1, 1))
    vs = min(gap_y / plot_h, 0.9 / max(rows - 1, 1))
    fig = make_subplots(rows=rows, cols=len(show), specs=specs,
                        column_widths=[ratios[c] for c in show],
                        subplot_titles=[titles[c] for c in show],
                        horizontal_spacing=hs, vertical_spacing=vs)
    fig.update_annotations(font_size=_px(S['font_title']))          # títulos dos subplots (como axes.titlesize)

    # --- Coluna 1: Granulação espacial 3D ---
    def wireframe(a):
        lines = [a[k, :] for k in range(a.shape[0])] + [a[:, k] for k in range(a.shape[1])]
        return [v for line in lines for v in list(line) + [None]]

    if 1 in show:
        p3D = dict(row=1, col=gc[1])
        for i, cloud in enumerate(teda.c):
            isGM = cloud.ID == 'GM'
            color = black if isGM else colors[i]
            name = 'GM' if isGM else f'G{cloud.ID}'
            group = dict(legendgroup=name, legend='legend', showlegend=False)
            mx, my, mz = np.asarray(cloud.mean)[-3:]
            r = radii[i]

            # Entrada da legenda do grânulo (clique liga/desliga o grânulo inteiro)
            fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], mode='markers',
                                       marker=dict(size=_spx(S['leg3d_s']), color=color), name=name,
                                       legendgroup=name, legend='legend'), **p3D)

            if not isGM:
                pts = np.array(cloud.x)[:, -3:]
                fig.add_trace(go.Scatter3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode='markers',
                                           marker=dict(size=_spx(S['pt3d_s']), color=color, opacity=0.5),
                                           name=name, **group), **p3D)

            # Eixos do grânulo (segmentos de comprimento 2R passando pelo centro)
            fig.add_trace(go.Scatter3d(x=[mx, mx, None, mx, mx, None, mx-r, mx+r],
                                       y=[my, my, None, my-r, my+r, None, my, my],
                                       z=[mz-r, mz+r, None, mz, mz, None, mz, mz],
                                       mode='lines', line=dict(color=color, width=_px(S['axes3d_lw'])), opacity=0.5,
                                       hoverinfo='skip', **group), **p3D)

            fig.add_trace(go.Scatter3d(x=[mx], y=[my], z=[mz], mode='markers',
                                       marker=dict(symbol='cross', size=_spx(S['center_s'], S['center_lw']), color=color),
                                       name=f'{name} ({glabel})', **group), **p3D)

            # Hiperesfera: superfície + wireframe
            u = np.linspace(0, 2 * np.pi, 20)
            v = np.linspace(0, np.pi, 20)
            sx = r * np.outer(np.cos(u), np.sin(v)) + mx
            sy = r * np.outer(np.sin(u), np.sin(v)) + my
            sz = r * np.outer(np.ones(np.size(u)), np.cos(v)) + mz
            fig.add_trace(go.Surface(x=sx, y=sy, z=sz, colorscale=[[0, color], [1, color]],
                                     opacity=0.05, showscale=False, hoverinfo='skip', **group),
                          **p3D)
            fig.add_trace(go.Scatter3d(x=wireframe(sx), y=wireframe(sy), z=wireframe(sz), mode='lines',
                                       line=dict(color=color, width=_px(S['wire_lw'])), opacity=0.3,
                                       hoverinfo='skip', **group), **p3D)

        fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], mode='markers',
                                   marker=dict(symbol='cross', size=_spx(S['center_s'], S['center_leg_lw']), color=black),
                                   name=glabel, legend='legend'), **p3D)

    # --- Coluna 2: Granulação temporal do IED ---
    if 2 in show:
        # Escala comum a todos os atributos: mesmos [L, U] e ticks (e linhas de grade) do modo 'plt'
        dL, dU, dticks = _DSIScale(teda, ftrs, h)
        pfx = 'IED' if language == 'pt' else 'DSI'
        mid = ftrs // 2
        for j in range(ftrs):
            pos = dict(row=2*j+1, col=gc[2])
            for i, cloud in enumerate(teda.c):
                if cloud.ID == 'GM' or len(cloud.x) == 0: continue
                y = np.array(cloud.x).T[-ftrs+j]
                fig.add_trace(go.Scatter(x=cloud.t, y=y, mode='markers',
                                         marker=dict(size=_mpx(S['dsi_ms']), color=colors[i]),
                                         name=f'G{cloud.ID}', showlegend=False), **pos)
            # Nome do atributo dentro do gráfico; título do eixo y só no gráfico do meio
            fig.add_annotation(x=0.01, y=0.97, xref='x domain', yref='y domain', text=f'{pfx}-{dim-ftrs+j+1}',
                               showarrow=False, xanchor='left', yanchor='top',
                               font=dict(size=_px(S['font_small'])), **pos)
            fig.update_yaxes(title_text=(yAxisTitle[1] if j == mid else None), range=[dL, dU],
                             tickvals=dticks, ticktext=[_TickText(v) for v in dticks],
                             tickfont=dict(size=_px(S['font_small'])), **pos)
            fig.update_xaxes(title_text=(xAxisTitle[1] if j == ftrs-1 else None),
                             showticklabels=(j == ftrs-1), **pos)

    # --- Coluna 3: Predições de RUL (topo) e HI (base) ---
    def band(lo, hi, name, fillcolor, legend, pos):
        fig.add_trace(go.Scatter(x=xS, y=lo, mode='lines', line=dict(width=0),
                                 hoverinfo='skip', showlegend=False, legend=legend), **pos)
        fig.add_trace(go.Scatter(x=xS, y=hi, mode='lines', line=dict(width=0), fill='tonexty',
                                 fillcolor=fillcolor, hoverinfo='skip', name=name, legend=legend), **pos)

    if 3 in show:
        pRUL, pHI = dict(row=1, col=gc[3]), dict(row=ftrs+1, col=gc[3])

        for y, name, color, dash, lnwdth, mrkr in zip(yS, names, colors2, dashes, lnwdths, mrkrs):
            fig.add_trace(go.Scatter(x=xS, y=y, mode=('lines+markers' if mrkr else 'lines'),
                                     line=dict(color=color, width=lnwdth, dash=dash),
                                     marker=dict(symbol=mrkr, size=_mpx(S['rulP_ms']), color=color),
                                     name=name, showlegend=(name is not None), legend='legend2'), **pRUL)
        for y in (rulR*uL, rulR*uU):
            fig.add_trace(go.Scatter(x=xS, y=y, mode='lines', line=dict(color='black', width=_px(S['tol_lw'])),
                                     showlegend=False, legend='legend2'), **pRUL)
        band(rulR*uL, rulR*uU, Tolerance, 'rgba(0, 0, 0, 0.15)', 'legend2', pRUL)
        band(rulL, rulU, Uncertainty, cyan, 'legend2', pRUL)

        for i, cloud in enumerate(teda.c):
            fig.add_trace(go.Scatter(x=cloud.t2, y=cloud.rulM, mode='markers',
                                     marker=dict(symbol='circle', size=_mpx(S['gran_ms']), color=colors[i]),
                                     name=('GM' if cloud.ID == 'GM' else f'G{cloud.ID}'),
                                     showlegend=False, legend='legend2'), **pRUL)

        if xi is None: xi = xS[int(0.2*len(xS)):][0]
        if xf is None: xf = int(xS[-1]*1.075)
        if yi is None: yi = 0
        if yf is None:
            yf = int(1.025*np.max(rulU[int(0.25*len(rulU)):int(0.75*len(rulU))]))

        yc = yi + 0.1*(yf-yi)
        xc = xi + 0.05*(xf-xi)

        fig.add_annotation(x=xc, y=yc, text=title_rul, showarrow=False, xanchor='left',
                           yanchor='bottom', font=dict(size=_px(S['font'])), **pRUL)
        fig.update_xaxes(range=[xi, xf], showticklabels=False, ticks='', **pRUL)
        fig.update_yaxes(range=[yi, yf], title_text=yAxisTitle[2], **pRUL)

        fig.add_trace(go.Scatter(x=xS, y=hiR, mode='lines', line=dict(color='black', width=_px(S['hiR_lw'])),
                                 name='HI-R', legend='legend3'), **pHI)
        fig.add_trace(go.Scatter(x=xS, y=hiP, mode='lines+markers', line=dict(color='blue', width=_px(S['hiP_lw'])),
                                 marker=dict(size=_mpx(S['hiP_ms']), color='blue'), name='HI-P', legend='legend3'), **pHI)
        for y in (hiL, hiU):
            fig.add_trace(go.Scatter(x=xS, y=y, mode='lines', line=dict(color='blue', width=_px(S['hiLU_lw']), dash='dash'),
                                     showlegend=False, legend='legend3'), **pHI)
        band(hiL, hiU, Uncertainty, cyan, 'legend3', pHI)
        # HI previsto pintado com a cor de cada grânulo ativado no passo (como na RUL)
        for i, cloud in enumerate(teda.c):
            hiM = getattr(cloud, 'hiM', [])
            if len(hiM) == len(cloud.t2) and len(hiM) > 0:
                fig.add_trace(go.Scatter(x=cloud.t2, y=hiM, mode='markers',
                                         marker=dict(symbol='circle', size=_mpx(S['gran_ms']), color=colors[i]),
                                         name=('GM' if cloud.ID == 'GM' else f'G{cloud.ID}'),
                                         showlegend=False, legend='legend3'), **pHI)

        hL = np.min(hiL[int(0.2*len(xS)):])
        hU = np.max(hiU[int(0.2*len(xS)):])
        if yi2 is None: yi2 = hL - (5/90) * (hU-hL)
        if yf2 is None: yf2 = hU + (5/90) * (hU-hL)
        yc = yi2 + 0.1*(yf2-yi2)

        fig.add_annotation(x=xc, y=yc, text=title_hi, showarrow=False, xanchor='left',
                           yanchor='bottom', font=dict(size=_px(S['font'])), **pHI)
        fig.update_xaxes(range=[xi, xf], title_text=xAxisTitle[3], **pHI)
        fig.update_yaxes(range=[yi2, yf2], title_text=yAxisTitle[3], **pHI)

    # --- Coluna 4: WAPE das predições ---
    if 4 in show:
        pWR, pWH = dict(row=1, col=gc[4]), dict(row=ftrs+1, col=gc[4])
        end = min(len(xS), len(teda.wape_HI_hist))
        for hist, label, color, pos in ((teda.wape_RUL_hist, wapes[0], 'blue', pWR),
                                        (teda.wape_HI_hist, wapes[1], 'red', pWH)):
            fig.add_trace(go.Scatter(x=xS[:end], y=hist[:end], mode='lines',
                                     line=dict(color=color, width=_px(S['wape_lw'])), name=label,
                                     showlegend=False), **pos)
            fig.add_annotation(x=0.55, y=0.85, xref='x domain', yref='y domain', text=label,
                               showarrow=False, xanchor='left', yanchor='bottom',
                               font=dict(size=_px(S['font'])), **pos)
            fig.add_annotation(x=xS[-1], y=hist[-1], text=f'{hist[-1]:.3f}', showarrow=True,
                               arrowhead=2, arrowsize=1, arrowwidth=_px(S['axes_lw']), ax=-35, ay=30,
                               font=dict(size=_px(S['font_small'])), **pos)
            fig.update_yaxes(title_text=yAxisTitle[4], **pos)
        fig.update_xaxes(showticklabels=False, ticks='', **pWR)
        fig.update_xaxes(title_text=xAxisTitle[5], **pWH)

    # --- Layout geral ---
    axes_style = dict(showgrid=True, gridcolor=gridc, gridwidth=_px(S['grid_lw']), zeroline=False,
                      showline=True, linecolor='black', linewidth=_px(S['axes_lw']), mirror=True,
                      tickfont=dict(size=f_tick), title_font=dict(size=f_lab), title_standoff=4)
    fig.update_xaxes(**axes_style)
    fig.update_yaxes(**{k: v for k, v in axes_style.items() if k != 'tickfont'})   # y: preserva a fonte da coluna 2
    for r_ in range(1, rows + 1):
        for c_ in [gc[c] for c in show if c != 1]:
            if c_ == gc.get(2): continue
            fig.update_yaxes(tickfont=dict(size=f_tick), row=r_, col=c_)
    for c in (3, 4):
        if c not in show: continue
        for row in (1, ftrs+1):
            fig.update_xaxes(griddash='dash', row=row, col=gc[c])
            fig.update_yaxes(griddash='dash', row=row, col=gc[c])

    boxed = dict(bordercolor='#888', borderwidth=_px(S['axes_lw']), font=dict(size=_px(S['font_small'])))
    legends = {}

    # Legendas: 3D abaixo da cena (ncol colunas), RUL e HI no canto superior direito
    if 1 in show:
        axis3d = dict(backgroundcolor=gray, showbackground=True, gridcolor='gray',
                      title_font=dict(size=_px(S['font_small'])))
        fig.update_scenes(xaxis=dict(title_text=xAxisTitle[0], **axis3d),
                          yaxis=dict(title_text=yAxisTitle[0], **axis3d),
                          zaxis=dict(title_text=zAxisTitle[0], **axis3d),
                          domain_y=[0.16, 1], **p3D)
        sx0, sx1 = fig.layout.scene.domain.x
        legends['legend'] = dict(orientation='h', x=(sx0+sx1)/2, y=0.14, xanchor='center', yanchor='top',
                                 entrywidth=(sx1-sx0)/ncol, entrywidthmode='fraction',
                                 itemsizing='constant', bgcolor=gray, **boxed)
    if 3 in show:
        rx1 = fig.get_subplot(**pRUL).xaxis.domain[1]
        ry1 = fig.get_subplot(**pRUL).yaxis.domain[1]
        hy1 = fig.get_subplot(**pHI).yaxis.domain[1]
        legends['legend2'] = dict(x=rx1, y=ry1, xanchor='right', yanchor='top',
                                  bgcolor='rgba(255, 255, 255, 0.8)', **boxed)
        legends['legend3'] = dict(x=rx1, y=hy1, xanchor='right', yanchor='top',
                                  bgcolor='rgba(255, 255, 255, 0.8)', **boxed)

    fig.update_layout(
        width=int(round(w * SCREEN_DPI)), height=int(round(h * SCREEN_DPI)),   # polegadas -> px
        font=dict(size=_px(S['font'])),
        template='plotly_white',
        plot_bgcolor=gray,
        paper_bgcolor='white',
        margin=dict(l=m_l, r=m_r, t=m_t, b=m_b),
        **legends
    )

    if mergeID:
        fig.add_annotation(text=merged_track, xref='paper', yref='paper', x=0.5, y=0,
                           yshift=-45, showarrow=False, font=dict(size=_px(S['font']), color='black'),
                           xanchor='center', yanchor='top')

    if out is not None:
        fig.write_image(out, scale=3)

    fig.show()

def PlotDSI_3D_PLT(teda,uncertainty=0.25, w=None, h=None,
                    yi=None,yf=None,yi2=None,yf2=None,
                    xi=None,xf=None,ftrs=3, out=None, language='en',
             mergeID=False, m1=4, m2=3, m3=3, ncol=4, HideCol=None, dsi_mode='last3', gcolor='index'):
    '''
    dsi_mode: tratamento de DSI com 4 ou mais atributos (RS com 4+ colunas)
        'last3': coluna 1 (granulação espacial 3D) usa apenas os 3 últimos atributos do DSI
                 (projeção dos centros, pontos e hiperesferas nesses 3 eixos; raio inalterado)
        'hide' : oculta a coluna 1
    A coluna 2 mostra os ftrs últimos atributos (ftrs limitado à dimensão do DSI).
    '''
    if w is None: w = 15

    if h is None: h = 4
    S = _PlotSizes(m1, m2, m3)      # tamanhos em pt, compartilhados com o modo 'ply'

    if language == 'pt':
        title=['Granulação Espacial do IED','Granulação Temporal do IED','Predições de RUL e HI']
        yAxisTitle=['IED-X','IED/Ciclo','RUL/Ciclo','IS/Ciclo','WAPE/Ciclo','WAPE/Ciclo']
        xAxisTitle=['IED-Y','Ciclo','Ciclo','Ciclo','Ciclo','Ciclo']
        zAxisTitle=['IED-Z','IED/Ciclo','RUL/Ciclo']
        title_rul, title_hi, title_wape = ['Predição de RUL',' Predição de IS', 'WAPE das Predições']
        wapes = ['WAPE-RUL','WAPE-IS']
        names = ['VUR-R','VUR-P',None,None]
        Tolerance = f'Tol-{int(uncertainty*100)}%'
        Uncertainty = f'Incerteza'
        glabel = 'Centro-G'

    else:
        title=['IEDs Spatial Granulation','IEDs Temporal Granulation','RUL and HI Predictions']
        yAxisTitle=['DSI-X','DSI/Cycle','RUL/Cycle','HI/Cycle','WAPE/Cycle','WAPE/Cycle']
        xAxisTitle=['DSI-Y','Cycle','Cycle','Cycle','Cycle','Cycle']
        zAxisTitle=['DSI-Z','DSI/Cycle','RUL/Cycle']
        title_rul, title_hi, title_wape = ['RUL Prediction',' HI Prediction', 'Prediction WAPE']
        wapes = ['WAPE-RUL','WAPE-HI']
        names = ['RUL-R','RUL-P',None,None]
        Tolerance = f'Tol-{int(uncertainty*100)}%'
        Uncertainty = f'Uncertainty'
        glabel = 'G-Center'
    uL, uU = 1-uncertainty,1+uncertainty

    # DSI com 4+ atributos: 3D com os 3 últimos (rótulos com o índice do atributo) ou coluna 1 oculta
    dim = len(np.asarray(teda.c[0].mean))
    ftrs = min(ftrs, dim)
    if dsi_mode not in ('last3', 'hide'): raise ValueError("dsi_mode deve ser 'last3' ou 'hide'.")
    if dim > 3:
        if dsi_mode == 'hide': HideCol = list(HideCol or []) + [1]
        pfx = 'IED' if language == 'pt' else 'DSI'
        xAxisTitle[0], yAxisTitle[0], zAxisTitle[0] = f'{pfx}-{dim-2}', f'{pfx}-{dim-1}', f'{pfx}-{dim}'

    L,U = np.inf,-np.inf
    mid = ftrs // 2
    colors = _GranuleColors(teda, 'rgba', gcolor)  # 'index' (plasma pela posição) ou 'id' (cor fixa por grânulo)
    colors2 = ['black', 'blue', 'blue', 'blue']
    lnstls = ['-', '-', '--', '--']
    lnwdths = S['rul_lw']
    mrkrs = [None, 'o', None,None]
    mrkrszs = [None, S['rulP_ms'], None, None]
    yS = [teda.rulR,teda.rulP,teda.rulL,teda.rulU]
    xS = teda.t

    radii = [cloud.R for cloud in teda.c]
    yticks = [i*0.25 for i in range(1,6)]+[0]
    merged_track = [(sorted(c.track, reverse=True)) for c in teda.c if len(c.track)>1]
    merged_track = [f'G{cloud[0]} = {cloud[1:]}' for cloud in merged_track]
    merged_track  = "; ".join(merged_track)
    if len(merged_track) == 0: merged_track = 'Merged Granules: None'
    else: merged_track = 'Merged Granules: ' + merged_track

    merged_clouds = []
    for cloud in teda.c:
        if len(cloud.track) > 1:
            merged_clouds.append(cloud.track)

    # Colunas visíveis (1: 3D, 2: IED temporal, 3: RUL/HI, 4: WAPE)
    ratios = {1: 1, 2: 0.7, 3: 1, 4: 0.5}
    show = [c for c in ratios if c not in (HideCol or [])]
    if len(show) == 0: return
    gc = {c: k for k, c in enumerate(show)}
    w = w * sum(ratios[c] for c in show) / sum(ratios.values())

    # Layout 'constrained': mede rótulos, títulos e legendas e ajusta os espaços para que nada se sobreponha
    # (vale para qualquer w, h); w_pad/h_pad = folga mínima em polegadas
    fig = plt.figure(figsize=(w, h), layout='constrained')
    fig.get_layout_engine().set(w_pad=4/72, h_pad=3/72, wspace=0.02, hspace=0.02)

    gs = fig.add_gridspec(nrows=ftrs, ncols=len(show), width_ratios=[ratios[c] for c in show])
    if 1 in show:
        ax1 = fig.add_subplot(gs[:, gc[1]], projection='3d')
    if 2 in show:
        ax2 = [fig.add_subplot(gs[i, gc[2]]) for i in range((ftrs))]

    if 3 in show:
        gs_col3 = gridspec.GridSpecFromSubplotSpec(
                nrows=2,
                ncols=1,
                subplot_spec=gs[:, gc[3]],
                hspace=0.05,          # Espaçamento vertical entre ax3 e ax4
                height_ratios=[1, 1]  # Força 50% de altura para cada um!
            )
        ax3 = fig.add_subplot(gs_col3[0, 0])
        ax4 = fig.add_subplot(gs_col3[1, 0])

    if 4 in show:
        gs_col4 = gridspec.GridSpecFromSubplotSpec(
                    nrows=2,
                    ncols=1,
                    subplot_spec=gs[:, gc[4]],
                    hspace=0.05,          # Espaçamento vertical entre ax3 e ax4
                    height_ratios=[1, 1]  # Força 50% de altura para cada um!
                )

        ax5 = fig.add_subplot(gs_col4[0, 0])
        ax6 = fig.add_subplot(gs_col4[1, 0])

    if 1 in show:
        for i, cloud in enumerate(teda.c):
            for x in cloud.x:

                r = radii[i]
                mx, my, mz = np.asarray(cloud.mean)[-3:]
                l = 1
                lx = [mx-l*r,mx+l*r]
                ly = [my-l*r,my+l*r]
                lz = [mz-l*r,mz+l*r]

                ms = [[[mx,mx],[my,my],lz],[[mx,mx],ly,[mz,mz]],[lx,[my,my],[mz,mz]]]

                for m in ms:
                    x_,y_,z_ = m
                    ax1.plot(x_,y_,z_,
                             color=(colors[i] if cloud.ID != 'GM' else 'black'),
                             linewidth=S['axes3d_lw'],alpha=0.5,)

                x = x[-3:]
                ax1.scatter(x[0], x[1], x[2],
                    color=(colors[i] if cloud.ID != 'GM' else 'black'),
                      alpha=0.5, marker='o',
                      s=(S['pt3d_s'] if cloud.ID != 'GM' else 0.00001))


            center = cloud.mean[-3:]
            ax1.scatter([], [], [],label=(f'G{cloud.ID}' if cloud.ID != 'GM' else 'GM'),
                        color=(colors[i] if cloud.ID != 'GM' else 'black'),
                          marker='o', s=S['leg3d_s'])
            ax1.scatter(center[0], center[1], center[2],
                        color=(colors[i] if cloud.ID != 'GM' else 'black'),
                          marker='+', s=S['center_s'],linewidths=S['center_lw'])

            if radii is not None :
                r = radii[i]
                u = np.linspace(0, 2 * np.pi, 20)
                v = np.linspace(0, np.pi, 20)
                x = r * np.outer(np.cos(u), np.sin(v)) + center[0]
                y = r * np.outer(np.sin(u), np.sin(v)) + center[1]
                z = r * np.outer(np.ones(np.size(u)), np.cos(v)) + center[2]
                ax1.plot_surface(x, y, z,
                                 color=(colors[i] if cloud.ID != 'GM' else 'black'),
                                   alpha=0.05,
                                linewidth=0, antialiased=True)
                ax1.plot_wireframe(x, y, z,
                                   color=(colors[i] if cloud.ID != 'GM' else 'black'),
                                     alpha=0.3, linewidth=S['wire_lw'])


        ax1.scatter([], [], [], color='black', marker='+', s=S['center_s'],linewidths=S['center_leg_lw'], label=glabel)
        ax1.set_title(title[0])
        ax1.set_xlabel(xAxisTitle[0], fontsize='small')
        ax1.set_ylabel(yAxisTitle[0], fontsize='small')
        ax1.set_zlabel(zAxisTitle[0], fontsize='small')
        ax1.legend(fontsize='small', facecolor="#d9d9d9", framealpha=1,
                   loc='lower center',
                   bbox_to_anchor=(0.5, -0.2),
                   ncol=ncol)
        #ax1.set_facecolor("#727272")  # Dark gray background
        # Set pane colors to a light gray shade
        ax1.xaxis.set_pane_color((0.85, 0.85, 0.85, 1.0))
        ax1.yaxis.set_pane_color((0.85, 0.85, 0.85, 1.0))
        ax1.zaxis.set_pane_color((0.85, 0.85, 0.85, 1.0))
        ax1.grid(color='gray', linestyle='--', linewidth=0.5)

    if 2 in show:
        # Escala comum a todos os atributos: mesmos [L, U] e ticks (e linhas de grade) do modo 'ply'
        dL, dU, dticks = _DSIScale(teda, ftrs, h)
        pfx = 'IED' if language == 'pt' else 'DSI'
        for j,ax in enumerate(ax2):
            for i, cloud in enumerate(teda.c):
                if cloud.ID == 'GM' or len(cloud.x) == 0: continue
                y = np.array(cloud.x).T[-ftrs+j]
                ax.plot(cloud.t, y, linestyle=' ', marker='o',
                        markersize=S['dsi_ms'], label=None, color=colors[i])

            ax.set_ylim(dL, dU)
            ax.set_yticks(dticks, [_TickText(v) for v in dticks])
            ax.tick_params(axis='y', labelsize='small')
            # Nome do atributo dentro do gráfico; título do eixo y só no gráfico do meio (não invade os vizinhos)
            ax.text(0.01, 0.95, f'{pfx}-{dim-ftrs+j+1}', transform=ax.transAxes, ha='left', va='top', fontsize='small')
            ax.set_ylabel(yAxisTitle[1] if j == mid else '', fontsize='small')
            if j < len(ax2)-1:
                ax.tick_params(axis='x', labelbottom=False)
            else:
                ax.set_xlabel(xAxisTitle[1], fontsize='small')
            if j==0: ax.set_title(title[1])
            ax.set_facecolor("#d9d9d9")
            ax.grid()

    if 3 in show:
        for y, name, color, linestyle,linewidth, marker,markersize in zip(yS, names, colors2, lnstls,lnwdths, mrkrs,mrkrszs):
            ax3.plot(xS, y, label=name, linestyle=linestyle, linewidth=linewidth,
                     marker=marker,markersize=markersize,
                     color=color)
        ax3.plot(xS, teda.rulR*uL, label=None, linestyle='-', linewidth=S['tol_lw'], color='black')
        ax3.plot(xS, teda.rulR*uU, label=None, linestyle='-', linewidth=S['tol_lw'], color='black')
        ax3.fill_between(xS, teda.rulR*uL, teda.rulR*uU,
                             label=Tolerance,
                             color ='black',alpha=.15,)
        ax3.fill_between(xS, teda.rulU, teda.rulL,
                             label=Uncertainty,
                             color ='c',alpha=.3,)

        for i, cloud in enumerate(teda.c):
            ax3.plot(cloud.t2,cloud.rulM, linestyle=' ', marker='*', markersize=S['gran_ms'], color=colors[i], label=None)



        if xi is None: xi = xS[int(0.2*len(xS)):][0]
        if xf is None: xf = int(xS[-1]*1.075)
        if yi is None: yi = 0
        if yf is None:
            rulRU = teda.rulU
            yf = int(1.025*np.max(rulRU[int(0.25*len(rulRU)):int(0.75*len(rulRU))]))

        yc = yi + 0.1*(yf-yi)
        xc = xi + 0.05*(xf-xi)

        ax3.annotate(title_rul, xy=(xc,yc),fontsize='medium')
        ax3.set_title(title[-1])
        ax3.set_xlabel(None)
        ax3.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
        ax3.set_ylabel(yAxisTitle[2], fontsize='small')
        ax3.set_xlim(xi,xf)
        ax3.set_ylim(yi,yf)
        ax3.set_facecolor("#d9d9d9")
        ax3.grid(True, linestyle='--', alpha=0.6)
        ax3.legend(frameon=True,loc='upper right', fontsize='small',ncols=1)

        ax4.plot(xS, teda.hiR, label='HI-R', linestyle='-', linewidth=S['hiR_lw'], color='black')
        ax4.plot(xS, teda.hiP, label='HI-P', linestyle='-',marker='o',markersize=S['hiP_ms'], linewidth=S['hiP_lw'], color='blue')
        ax4.plot(xS, teda.hiL, label=None, linestyle='--', linewidth=S['hiLU_lw'], color='blue')
        ax4.plot(xS, teda.hiU, label=None, linestyle='--', linewidth=S['hiLU_lw'], color='blue')
        ax4.fill_between(xS, teda.hiL, teda.hiU,
                                 label=Uncertainty,
                                 color ='c',alpha=.3,)
        # HI previsto pintado com a cor de cada grânulo ativado no passo (como na RUL)
        for i, cloud in enumerate(teda.c):
            hiM = getattr(cloud, 'hiM', [])
            if len(hiM) == len(cloud.t2) and len(hiM) > 0:
                ax4.plot(cloud.t2, hiM, linestyle=' ', marker='*', markersize=S['gran_ms'], color=colors[i], label=None)

        hiL = np.min(teda.hiL[int(0.2*len(xS)):])
        hiU = np.max(teda.hiU[int(0.2*len(xS)):])

        if yi2 is None:
            yi2 = hiL - (5/90) * (hiU-hiL)

        if yf2 is None:
            yf2 = hiU + (5/90) * (hiU-hiL)

        yc = yi2 + 0.1*(yf2-yi2)

        ax4.annotate(title_hi, xy=(xc,yc),fontsize='medium')
        ax4.set_xlabel(xAxisTitle[3], fontsize='small')
        ax4.set_ylabel(yAxisTitle[3], fontsize='small')
        ax4.set_xlim(xi, xf)
        ax4.set_ylim(yi2, yf2)
        ax4.set_facecolor("#d9d9d9")
        ax4.grid(True, linestyle='--', alpha=0.6)
        ax4.legend(frameon=True, fontsize='small')

    if 4 in show:
        end = min(len(xS),len(teda.wape_HI_hist))
        ax5.annotate(wapes[0], xy=(0.55,0.85),xycoords='axes fraction',fontsize='medium')
        ax5.annotate(
                        f'{teda.wape_RUL_hist[-1]:.3f}',
                          xy=(xS[-1],teda.wape_RUL_hist[-1]), xycoords='data',
                    xytext=(0.90, 0.40),
                    textcoords='axes fraction',fontsize='small',
                    arrowprops=dict(facecolor='black', shrink=0.05, width=0.01,headwidth=5,headlength=5),
                    horizontalalignment='right',
                    verticalalignment='top')
        ax5.plot(xS[:end],teda.wape_RUL_hist[:end], label=wapes[1], linestyle='-', linewidth=S['wape_lw'], color='blue')
        ax5.set_title(title_wape)
        ax5.set_xlabel(None)
        ax5.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
        ax5.set_ylabel(yAxisTitle[4], fontsize='small')
        ax5.set_facecolor("#d9d9d9")
        ax5.grid(True, linestyle='--', alpha=0.6)

        ax6.annotate(wapes[1], xy=(0.55,0.85),xycoords='axes fraction',fontsize='medium')
        ax6.annotate(
                    f'{teda.wape_HI_hist[-1]:.3f}',
                      xy=(xS[-1],teda.wape_HI_hist[-1]), xycoords='data',
                xytext=(0.90, 0.40),
                textcoords='axes fraction',fontsize='small',
                arrowprops=dict(facecolor='black', shrink=0.05, width=0.01,headwidth=5,headlength=5),
                horizontalalignment='right',
                verticalalignment='top')

                #arrowprops=dict(facecolor='black', width=0.01,headwidth=5))
        ax6.plot(xS[:end],teda.wape_HI_hist[:end], label=wapes[0], linestyle='-', linewidth=S['wape_lw'], color='red')
        ax6.set_ylabel(yAxisTitle[5], fontsize='small')
        ax6.set_xlabel(xAxisTitle[5], fontsize='small')
        ax6.set_facecolor("#d9d9d9")
        ax6.grid(True, linestyle='--', alpha=0.6)
    if mergeID: fig.text(0.5, 0.1, merged_track, fontsize=10, ha='center', va='bottom', transform=fig.transFigure)
    _FitInside(fig)                 # todo o conteúdo dentro da figura w x h (exibição e arquivo)
    if out is not None and title is not None:
        plt.savefig(out, dpi=500, transparent=False)
    _ShowPLT(fig)                   # notebook: largura exata w*SCREEN_DPI px (mesmo tamanho do modo 'ply')



import plotly.express as px
def PlotGranulesSpace(teda, mode='markers',hold=False,
                       axis_titles=None, title="DSI Granulation", w=500, h=500):
    
    if axis_titles is None:
        xaxis_title, yaxis_title, zaxis_title = ['X Axis', 'Y Axis', 'Z Axis']
    else:
        xaxis_title, yaxis_title, zaxis_title = axis_titles

    fig = go.Figure()
    colors = px.colors.sample_colorscale("Plasma", np.linspace(0, 1, 1+len(teda.c)))
    means = []

    for i, (cloud, color) in enumerate(zip(teda.c, colors)):
            coords = np.array(cloud.x)
            x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]

            data_trace = go.Scatter3d(
                x=x, y=y, z=z,
                mode=mode,
                marker=dict(
                            #symbol='circle',
                            #symbol = 'cross',
                            symbol = ('circle' if cloud.ID != 'GM' else 'cross'),
                            size=3, 
                            color=(color if cloud.ID != 'GM' else 'Black'), 
                            opacity=(0.5 if cloud.ID != 'GM' else 0.0001),
                            line=dict(color=color, width=1)),
                name=(f'G{cloud.ID}' if cloud.ID != 'GM' else 'GM'),
                legendgroup=f'G{cloud.ID}',
                text=[f"x: {px_val:.2f}<br>y: {py_val:.2f}<br>z: {pz_val:.2f}" for px_val, py_val, pz_val in zip(x, y, z)],
                hovertemplate="%{text}<extra></extra>",
                showlegend=(True if cloud.ID != 'GM' else False)
            )
            fig.add_trace(data_trace)

    for i, (cloud, color) in enumerate(zip(teda.c, colors)):
        coords = np.array(cloud.x)
        x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
        mx, my, mz = cloud.mean
        means.append(cloud.mean)
        r = cloud.R
        
        u = np.linspace(0, 2 * np.pi, 30)
        v = np.linspace(0, np.pi, 30)
        sx = r * np.outer(np.cos(u), np.sin(v)) + mx
        sy = r * np.outer(np.sin(u), np.sin(v)) + my
        sz = r * np.outer(np.ones(np.size(u)), np.cos(v)) + mz

        l = 1
        lx = [mx-l*r,mx+l*r]
        ly = [my-l*r,my+l*r]
        lz = [mz-l*r,mz+l*r]

        ms = [[[mx,mx],[my,my],lz],[[mx,mx],ly,[mz,mz]],[lx,[my,my],[mz,mz]]]
        
        wf_x, wf_y, wf_z = [], [], []
        step = 3
        # Horizontal lines (parallels)
        for i_u in range(0, sx.shape[0], step):
            wf_x.extend(list(sx[i_u, :]) + [None])
            wf_y.extend(list(sy[i_u, :]) + [None])
            wf_z.extend(list(sz[i_u, :]) + [None])

        # Vertical lines (meridians)
        for j_v in range(0, sx.shape[1], step):
            wf_x.extend(list(sx[:, j_v]) + [None])
            wf_y.extend(list(sy[:, j_v]) + [None])
            wf_z.extend(list(sz[:, j_v]) + [None])
    
        color2 =(color if cloud.ID != 'GM' else 'black')
        surface_trace = go.Surface(

            z=sz, x=sx, y=sy,
            colorscale=[[0, color2], [1, color2]],
            showscale=False,
            name=(f'G{cloud.ID} Sphere' if cloud.ID != 'GM' else 'GM sphere'),
            hoverinfo='skip',
            xhoverformat='none',
            opacity=0.1,
            legendgroup=f'G{cloud.track}', 
            showlegend = True
        )

        wireframe_trace = go.Scatter3d(
            x=wf_x, y=wf_y, z=wf_z,
            mode='lines',
            line=dict(color=(color if cloud.ID != 'GM' else 'black'),
                       width=1.5),
            #name=(f'G{cloud.ID} Sphere' if cloud.ID != 'GM' else 'GM sphere'),
            opacity=0.25,
            hoverinfo='skip',
            legendgroup=f'G{cloud.track}', 
            showlegend=False
        )

        for m in ms:
            x,y,z = m
            mean_trace2 = go.Scatter3d(
                        x=x, y=y, z=z,
                        mode='lines',
                        
                        line=dict(color=(color if cloud.ID != 'GM' else 'black')
                                , width=2),
                        name='G Mean',   
                        hoverinfo='skip',
                        legendgroup=f'{cloud.mean}',              
                        showlegend=(False if cloud.ID != 'GM' else False))
            fig.add_trace(mean_trace2)
        
        # 3. Add traces without 'row' and 'col' parameters
        fig.add_trace(surface_trace)
        fig.add_trace(wireframe_trace)
    
        
    for i, (cloud, color) in enumerate(zip(teda.c, colors)):
            mx, my, mz = cloud.mean
            mean_trace = go.Scatter3d(
                x=[mx], y=[my], z=[mz],
                mode=mode,
                marker=dict(symbol='cross', size=5, 
                            color=(color if cloud.ID != 'GM' else 'black'),
                            opacity=0.75,
                            ),
                name=(f'G{cloud.ID} Mean' if cloud.ID != 'GM' else 'GM Mean'),               
                legendgroup=f'{cloud.mean}', 
                showlegend=True)
            fig.add_trace(mean_trace)


    # 4. Layout and 3D Scene Configuration
    fig.update_layout(
        title=title,
        width=w,
        height=h,
        hovermode='closest',
        template="plotly_white",
        scene=dict(
            xaxis_title=xaxis_title,
            yaxis_title=yaxis_title,
            zaxis_title=zaxis_title,
            aspectmode='cube',
            camera=dict(
                eye=dict(x=-1.5, y=1.5, z=1.2),
                center=dict(x=0, y=0, z=0),
                up=dict(x=0, y=0, z=1)
            )
        ),
        margin=dict(t=50, b=40, l=40, r=40),
        
    )

    if hold:
        return fig
    else: 
        fig.show()

def PlotSimulation(teda, mode='plt', uncertainty=0.25, w=None, h=None,
                   yi=None, yf=None, yi2=None, yf2=None,
                   xi=None, xf=None, ftrs=3, out=None, language='en',
                   mergeID=False, m1=4, m2=3, m3=3, ncol=4, HideCol=None, dsi_mode='last3', gcolor='index'):
    '''gcolor: cores dos grânulos -> 'index' (padrão: mapa plasma distribuído pelos grânulos do gráfico) ou
    'id' (cor fixa por ID, paleta categórica: o mesmo grânulo tem a mesma cor em todos os gráficos).'''

    # Sem predições (ex.: SimGranulation): oculta as colunas 3 (RUL/HI) e 4 (WAPE)
    if len(teda.rulP) == 0:
        HideCol = sorted(set(HideCol or []) | {3, 4})

    if mode == 'plt':
        PlotDSI_3D_PLT(teda, uncertainty, w, h, yi, yf, yi2, yf2,
                   xi, xf, ftrs, out, language, mergeID, m1, m2, m3, ncol, HideCol, dsi_mode, gcolor)
    elif mode == 'ply':
        PlotDSI_3D_PLY(teda, uncertainty, w, h, yi, yf, yi2, yf2,
                       xi, xf, ftrs, out, language, mergeID, m1, m2, m3, ncol, HideCol, dsi_mode, gcolor)

def PlotGranulation(teda, mode='plt', w=None, h=None, ftrs=3, out=None, language='en',
                    mergeID=False, m1=4, m2=3, ncol=4, dsi_mode='last3', gcolor='index'):
    '''
    Resultado de SimGranulation: granulação espacial 3D (coluna 1) e temporal (coluna 2) do DSI.
    mode: 'plt' (matplotlib) ou 'ply' (plotly). dsi_mode: 'last3' (3D com os 3 últimos atributos de DSI com 4+)
    ou 'hide' (oculta o 3D). As colunas de predição (RUL/HI) e WAPE são sempre ocultadas.
    '''
    PlotSimulation(teda, mode=mode, w=w, h=h, ftrs=ftrs, out=out, language=language,
                   mergeID=mergeID, m1=m1, m2=m2, ncol=ncol, HideCol=[3, 4], dsi_mode=dsi_mode, gcolor=gcolor)
