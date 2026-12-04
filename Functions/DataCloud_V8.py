import numpy as np
import math
from Testing.eRNN_R8 import *     # eRNN_R8: versão única (R4 + R5 + R6 + R7) em um só arquivo, sem herança;
                                  # idêntico bit a bit ao eRNN_R7 (Testing/eRNN_R8_check.py)


# Paleta categórica por ID: 19 cores de contraste máximo de Kelly (1965), sem branco, preto e cinza, na ordem
# original (cores consecutivas bem distintas: grânulos criados próximos no tempo, que costumam coexistir num
# gráfico, ficam com cores diferentes); repete a cada 19 IDs. Mesma paleta usada antes no TedaGraphs.
_ID_PALETTE = ('#FFB300', '#803E75', '#FF6800', '#A6BDD7', '#C10020', '#CEA262', '#007D34', '#F6768E', '#00538A',
               '#FF7A5C', '#53377A', '#FF8E00', '#B32851', '#F4C800', '#7F180D', '#93AA00', '#593315', '#F13A13',
               '#232C16')


def GranuleColor(ID):
    """
    Cor fixa de um grânulo a partir do seu ID, em RGBA (0-1): paleta de Kelly, repetida a cada 19 IDs.
    ID 'GM' (modelo global) ou não numérico -> preto. Sem dependência de matplotlib (código do modelo).
    """
    try:
        i = int(ID)
    except (TypeError, ValueError):
        return (0.0, 0.0, 0.0, 1.0)
    h = _ID_PALETTE[(i - 1) % len(_ID_PALETTE)].lstrip('#')
    return tuple(int(h[k:k + 2], 16) / 255 for k in (0, 2, 4)) + (1.0,)


class DataCloud:
	N=0
	def __init__(self,x,h,ID,rho,m,nI=1,nR=1,nO=1,ηS=[1,1,1],tau=1,sd=42,mode=None,act = 'tanh',feedback='symmetric',nPast=0,color=None):
		# nO: comprimento da saída Z_k (nPast passados + futuros); h_{k+1} = saída[nPast].
		# mode: argumento legado (None = não usado), mantido só para versões antigas do AutoCloud que o passam por posição.
		self.ID = ID
		self.track = [ID]
		# Cor do grânulo (RGBA 0-1): fixa pelo ID, ou a informada (fusão: a do grânulo mais antigo, AutoCloud)
		self.color = GranuleColor(ID) if color is None else tuple(color)
		self.merged = False
		self.merge = None
		self.n = 1
		self.dim = len(x)
		self.rho = rho
		self.m = m
		self.mean=x
		self.center=x
		self.meant=np.array(x).dot(np.array(x))
		self.ecc = np.array([])
		self.variance=0
		self.pertinency=1
		self.tipicality=1e-12
		self.nI = nI
		self.nR = nR
		self.nO = nO
		self.N1 = ηS[0]
		self.N2 = ηS[1]
		self.N3 = ηS[2]
		self.mode = mode
		self.tau = tau
		self.sd = sd
		self.act = act
		self.rnn = eRNN(self.nI, self.nR, self.nO,
					[self.N1, self.N2, self.N3], self.tau, self.sd, self.mode, self.act,
					feedback=feedback, nPast=nPast)
		self.x = [x]
		self.xid = [ID]                     # ID do grânulo que assimilou cada amostra de x (identidade de origem)
		self.rulP = np.array([])
		self.rulR = np.array([])
		self.rulM = []
		self.hiM = []                       # HI previsto nos passos em que o grânulo foi ativado (gráficos)
		self.rulU = []
		self.rulL = []
		self.t = []
		self.t2 = []
		self.V_ = np.array([])
		self.R_ = np.array([])
		self.R = 0
		self.Rmax = 0
		self.Recc = 0
		self.Vecc = 0
		self.Vmax = 0
		self.xMax = x
		self.xMin = x
		self.xRef = x
		self.xIni = x
		self.sp = 0
		self.sp_hist = np.array([])
		self.sp_sum = 0
		self.cov = 1
		self.cov_hist = np.array([])
		self.V = 0
	
	def PrintParams(self):
		if self.ID != 'GM':
			print( f'Granule: G{self.ID} | Radius: {self.R:2.5f} | Volume {self.V:2.5f} | Coverage {self.cov:2.5f} | Specificity {self.sp:2.5f}')
		else:
			print( f'Granule: {self.ID} | Radius: {self.R:2.5f} | Volume {self.V:2.5f} | Coverage {self.cov:2.5f} | Specificity {self.sp:2.5f}')
		
		
	def AddDataClaud(self,x,t,store=False):
		self.n=2
		self.mean=(self.mean+x)/2
		self.meant=((self.meant)/2) + (x.dot(x))/2
		self.variance=self.meant-self.mean.dot(self.mean)
		if store:
			self.t.append(t)
			self.x.append(x)
			self.xid.append(self.ID)

	def UpdateDataCloud(self,n,mean,meant,variance,tipicality,t,x,store=False):
		self.n=n
		self.mean=mean
		self.meant=meant
		self.variance=variance
		self.tipicality=tipicality
		self.Recc = np.sqrt(self.variance * self.m**2)
		self.Vecc = (math.pi ** (self.dim / 2)) / math.gamma((self.dim / 2) + 1) * (self.Recc ** self.dim)

		if store:
			self.t.append(t)
			self.x.append(x)
			self.xid.append(self.ID)
			#print(self.xid[-1])

	def AdjustBounds(self, x, k, density=False):
			dim = self.dim
			R = np.sqrt(self.variance*(self.m**2))
			self.R = R
			self.R_ = np.append(self.R_,R)
			self.V = (math.pi ** (dim / 2)) / math.gamma((dim / 2) + 1) * (self.R ** dim)


	def restart(self):
		self.x = []
		self.xid = []                     # ID do grânulo que assimilou cada amostra de x (identidade de origem)
		self.rulP = np.array([])
		self.rulR = np.array([])
		self.rulM = []
		self.hiM = []                       # HI previsto nos passos em que o grânulo foi ativado (gráficos)
		self.rulU = []
		self.rulL = []
		self.t = []
		self.t2 = []
