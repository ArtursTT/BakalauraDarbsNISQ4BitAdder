#Autors: Artūrs Teodors Teikmanis
#
#Qiskit balstīts skripts, kas implementē ~5 dažādu saskaitīšanas algoritmu kvantu ķēdes, gan simulācijā, gan uz IBM NISQ datoriem
#Lietots Qiskit v2.4.1 ar attiecīgajām atkarībām
from qiskit import QuantumRegister, ClassicalRegister, QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import SamplerV2 as Sampler
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit.circuit import Measure
from qiskit_aer import Aer
import numpy as np
from qiskit_ibm_runtime.fake_provider import FakeMarrakesh

#Atgriež QuantumCircuit qc, kurā īsteno skaitļu x+y, kur x<16, y<16
#Implementē saskaitīšanas algoritmu no (https://arxiv.org/pdf/2501.16802)
def sublinear4BitAdder(x,y):
    a = QuantumRegister(4)
    b = QuantumRegister(4)
    c = QuantumRegister(1)
    cr = ClassicalRegister(5)
    qc = QuantumCircuit(a,b,c,cr)
    qc.initialize(x,a)
    qc.initialize(y,b)
    qc.cx(a[1],b[1])
    qc.cx(a[2],b[2])
    qc.cx(a[3],b[3])
    qc.cx(a[3],c[0])
    qc.cx(a[2],a[3])
    qc.cx(a[1],a[2])
    qc.ccx(a[0],b[0],a[1])
    qc.ccx(a[2],b[2],a[3])
    qc.mcx([a[1],b[1],b[2]],a[3])
    qc.ccx(a[1],b[1],a[2])
    qc.ccx(a[3],b[3],c[0])
    qc.cx(a[1],b[1])
    qc.cx(a[2],b[2])
    qc.cx(a[3],b[3])
    qc.x(b[1])
    qc.x(b[2])
    qc.ccx(a[2],b[2],a[3])
    qc.ccx(a[1],b[1],a[2])
    qc.ccx(a[0],b[0],a[1])
    qc.x(b[1])
    qc.x(b[2])
    qc.cx(a[1],a[2])
    qc.cx(a[2],a[3])
    qc.cx(a[0],b[0])
    qc.cx(a[1],b[1])
    qc.cx(a[2],b[2])
    qc.cx(a[3],b[3])
    qc.measure(b[0],cr[0])
    qc.measure(b[1],cr[1])
    qc.measure(b[2],cr[2])
    qc.measure(b[3],cr[3])
    qc.measure(c[0],cr[4])
    return qc

#Atgriež QuantumCircuit qc, kurā īsteno skaitļu x+y, kur x<16, y<16
#Implementē saskaitīšanas algoritmu no (https://arxiv.org/pdf/0910.2530)
def takahashi4BitAdder(x,y):
    a = QuantumRegister(4)
    b = QuantumRegister(4)
    c = QuantumRegister(1)
    cr = ClassicalRegister(5)
    qc = QuantumCircuit(a,b,c,cr)
    qc.initialize(x,a)
    qc.initialize(y,b)
    qc.cx(a[1],b[1])
    qc.cx(a[2],b[2])
    qc.cx(a[3],b[3])
    qc.cx(a[3],c[0])
    qc.cx(a[2],a[3])
    qc.cx(a[1],a[2])
    qc.ccx(a[0],b[0],a[1])
    qc.ccx(a[1],b[1],a[2])
    qc.ccx(a[2],b[2],a[3])
    qc.ccx(a[3],b[3],c[0])
    qc.cx(a[3],b[3])
    qc.ccx(a[2],b[2],a[3])
    qc.cx(a[2],b[2])
    qc.ccx(a[1],b[1],a[2])
    qc.cx(a[1],b[1])
    qc.ccx(a[0],b[0],a[1])
    qc.cx(a[1],a[2])
    qc.cx(a[2],a[3])
    qc.cx(a[0],b[0])
    qc.cx(a[1],b[1])
    qc.cx(a[2],b[2])
    qc.cx(a[3],b[3])
    qc.measure(b[0],cr[0])
    qc.measure(b[1],cr[1])
    qc.measure(b[2],cr[2])
    qc.measure(b[3],cr[3])
    qc.measure(c[0],cr[4])
    return qc


#Atgriež QuantumCircuit qc, kurā īsteno skaitļu x+y, kur x<16, y<16
#Implementē saskaitīšanas algoritmu no (https://quantum-journal.org/papers/q-2018-06-18-74/pdf/)
def gidney4BitAdder(x,y):
    a = QuantumRegister(4)
    b = QuantumRegister(4)
    c = QuantumRegister(5)
    cr = ClassicalRegister(5)
    qc = QuantumCircuit(a,b,c,cr)
    qc.initialize(x,a)
    qc.initialize(y,b)
    qc.initialize(0,c)
    
    gidneyANDComputation(qc,a[0],b[0],c[0])
    qc.cx(c[0],a[1])
    qc.cx(c[0],b[1])
    gidneyANDComputation(qc,a[1],b[1],c[1])
    qc.cx(c[0],c[1])
    qc.cx(c[1],a[2])
    qc.cx(c[1],b[2])
    gidneyANDComputation(qc,a[2],b[2],c[2])
    qc.cx(c[1],c[2])    
    qc.cx(c[2],a[3])
    qc.cx(c[2],b[3])
    gidneyANDComputation(qc,a[3],b[3],c[3])
    qc.cx(c[2],c[3])
    qc.cx(c[3],c[4])
    qc.cx(c[2],c[3])
    gidneyANDUncomputation(qc,a[3],b[3],c[3],cr[0])
    qc.cx(c[2],a[3])        
    qc.cx(c[1],c[2])        
    gidneyANDUncomputation(qc,a[2],b[2],c[2],cr[0])
    qc.cx(c[1],a[2])        
    qc.cx(c[0],c[1])    
    gidneyANDUncomputation(qc,a[1],b[1],c[1],cr[0])    
    qc.cx(c[0],a[1])
    gidneyANDUncomputation(qc,a[0],b[0],c[0],cr[0])

    qc.cx(a[0],b[0])
    qc.cx(a[1],b[1])
    qc.cx(a[2],b[2])
    qc.cx(a[3],b[3])
    qc.measure(b[0],cr[0])
    qc.measure(b[1],cr[1])
    qc.measure(b[2],cr[2])
    qc.measure(b[3],cr[3])
    qc.measure(c[4],cr[4])
    return qc



#Atgriež QuantumCircuit qc, kurā īsteno skaitļu x+y, kur x<16, y<16
#Implementē saskaitīšanas algoritmu no (https://arxiv.org/pdf/2405.02523)
def optimalDepthWithGidney4BitAdder(x,y):
    a = QuantumRegister(4)
    b = QuantumRegister(4)
    c = QuantumRegister(11)
    cr = ClassicalRegister(5)
    qc = QuantumCircuit(a,b,c,cr)
    qc.initialize(x,a)
    qc.initialize(y,b)
        
    qc.ccx(a[0],b[0],c[1])
    qc.ccx(a[1],b[1],c[2])
    qc.ccx(a[2],b[2],c[3])
    qc.ccx(a[3],b[3],c[4])
    
    qc.cx(a[0],b[0])
    qc.cx(a[1],b[1])
    qc.cx(a[2],b[2])
    qc.cx(a[3],b[3])
    
    gidneyANDComputation(qc,b[0],b[1],c[5])
    qc.cx(c[6],c[5])
    gidneyANDComputation(qc,b[2],b[3],c[8])
    qc.cx(c[8],c[7])
    
    qc.ccx(c[1],b[1],c[2])
    qc.ccx(c[2],b[3],c[4])
    qc.cx(c[5],c[9])
    qc.cx(c[2],c[10])
    qc.ccx(c[2],b[2],c[3])
    qc.ccx(b[3],c[10],c[4])
    qc.cx(c[2],c[10])    
    qc.cx(c[5],c[9])
    
    gidneyANDUncomputation(qc,b[2],b[3],c[8],cr[0])    
    qc.cx(c[8],c[7])
    gidneyANDUncomputation(qc,b[0],b[1],c[6],cr[0])
    qc.cx(c[6],c[5])
    
    qc.cx(b[0],c[0])
    qc.cx(b[1],c[1])
    qc.cx(b[2],c[2])
    qc.cx(b[3],c[3])

    qc.cx(a[0],b[0])
    qc.cx(a[1],b[1])
    qc.cx(a[2],b[2])
    qc.cx(a[3],b[3])
                  
    qc.measure(c[0],cr[0])
    qc.measure(c[1],cr[1])
    qc.measure(c[2],cr[2])
    qc.measure(c[3],cr[3])
    qc.measure(c[4],cr[4])
    return qc

#Atgriež QuantumCircuit qc, kurā īsteno skaitļu x+y, kur x<16, y<16
#Implementē saskaitīšanas algoritmu no (https://arxiv.org/pdf/2405.02523)
def optimalDepth4BitAdder(x,y):
    a = QuantumRegister(4)
    b = QuantumRegister(4)
    c = QuantumRegister(9)
    cr = ClassicalRegister(5)
    qc = QuantumCircuit(a,b,c,cr)
    qc.initialize(x,a)
    qc.initialize(y,b)
        
    qc.ccx(a[0],b[0],c[1])
    qc.ccx(a[1],b[1],c[2])
    qc.ccx(a[2],b[2],c[3])
    qc.ccx(a[3],b[3],c[4])
    
    qc.cx(a[0],b[0])
    qc.cx(a[1],b[1])
    qc.cx(a[2],b[2])
    qc.cx(a[3],b[3])
    
    qc.ccx(b[0],b[1],c[5])    
    qc.ccx(b[2],b[3],c[6])

    qc.ccx(c[1],b[1],c[2])
    qc.ccx(c[2],b[3],c[4])
    qc.cx(c[5],c[7])
    qc.cx(c[2],c[8])
    qc.ccx(c[2],b[2],c[3])
    qc.ccx(b[3],c[8],c[4])
    qc.cx(c[2],c[8])    
    qc.cx(c[5],c[7])
    
    qc.ccx(b[0],b[1],c[5])
    qc.ccx(b[2],b[3],c[6])
    
    qc.cx(b[0],c[0])
    qc.cx(b[1],c[1])
    qc.cx(b[2],c[2])
    qc.cx(b[3],c[3])

    qc.cx(a[0],b[0])
    qc.cx(a[1],b[1])
    qc.cx(a[2],b[2])
    qc.cx(a[3],b[3])
                  
    qc.measure(c[0],cr[0])
    qc.measure(c[1],cr[1])
    qc.measure(c[2],cr[2])
    qc.measure(c[3],cr[3])
    qc.measure(c[4],cr[4])
    return qc

#Implementē Gidneja AND pirmo daļu, no (https://quantum-journal.org/papers/q-2018-06-18-74/pdf/)
def gidneyANDComputation(f_qc,f_qr1,f_qr2,f_ar):
    f_qc.h(f_ar) #
    f_qc.t(f_ar) #Aizvietoju ancilārā kubita inicializāciju T stāvoklī ar H un T operācijām
    f_qc.cx(f_qr1,f_ar)
    f_qc.cx(f_qr2,f_ar)
    f_qc.cx(f_ar,f_qr1)
    f_qc.cx(f_ar,f_qr2)
    f_qc.tdg(f_qr1)
    f_qc.tdg(f_qr2)
    f_qc.t(f_ar)
    f_qc.cx(f_ar,f_qr1)
    f_qc.cx(f_ar,f_qr2)
    f_qc.h(f_ar)
    f_qc.s(f_ar)
    
#Implementē Gidneja AND pāra otro daļu, no (https://quantum-journal.org/papers/q-2018-06-18-74/pdf/)
def gidneyANDUncomputation(f_qc,f_qr1,f_qr2,f_ar,f_cr):
    f_qc.h(f_ar)
    f_qc.measure(f_ar,f_cr)
    with f_qc.if_test((f_cr,1)):
        f_qc.cz(f_qr1,f_qr2)

def runQCOnNISQ(qc,name,shots):
    service = QiskitRuntimeService()
    backend = service.least_busy(simulator=False, operational=True)
    runQC(qc,backend,name,shots)
def runQCSimulation(qc,name,shots):
    backend = FakeMarrakesh()    
    runQC(qc,backend,name,shots)
    
def runQC(qc,backend,name,shotCount):        
    pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
    isa_circuit = pm.run(qc)
    sampler = Sampler(mode=backend)
    job = sampler.run([isa_circuit],shots=shotCount)
    vals = job.result()[0].join_data().get_counts()    
    
    with open("results.txt","a") as f:    
        f.write(name)
        f.write(" result:")
        f.write(str(vals))
        f.write("\n")


#0+0 tests, sagaidāmais rezultāts: 00000
runQCSimulation(sublinear4BitAdder(0,0),"Sublinear Depth Adder 0+0 Simulation",100)
runQCSimulation(optimalDepth4BitAdder(0,0),"Optimal Depth (Toffoli) Adder 0+0 Simulation",100)
runQCSimulation(optimalDepthWithGidney4BitAdder(0,0),"Optimal Depth (Gidney) Adder 0+0 Simulation",100)
runQCSimulation(takahashi4BitAdder(0,0),"Takahashi Adder 0+0 Simulation",100)
runQCSimulation(gidney4BitAdder(0,0),"Gidney Adder 0+0 Simulation",100)
runQCOnNISQ(sublinear4BitAdder(0,0),"Sublinear Depth Adder 0+0 NISQ Run",10000)
runQCOnNISQ(optimalDepth4BitAdder(0,0),"Optimal Depth (Toffoli) Adder 0+0 NISQ Run",10000)
runQCOnNISQ(optimalDepthWithGidney4BitAdder(0,0),"Optimal Depth (Gidney) Adder 0+0 NISQ Run",10000)
runQCOnNISQ(takahashi4BitAdder(0,0),"Takahashi Adder 0+0 NISQ Run",10000)
runQCOnNISQ(gidney4BitAdder(0,0),"Gidney Adder 0+0 NISQ Run",10000)

#3+12 tests, sagaidāmais rezultāts: 01111
runQCSimulation(sublinear4BitAdder(3,12),"Sublinear Depth Adder 3+12 Simulation",100)
runQCSimulation(optimalDepth4BitAdder(3,12),"Optimal Depth (Toffoli) Adder 3+12 Simulation",100)
runQCSimulation(optimalDepthWithGidney4BitAdder(3,12),"Optimal Depth (Gidney) Adder 3+12 Simulation",100)
runQCSimulation(takahashi4BitAdder(3,12),"Takahashi Adder 3+12 Simulation",100)
runQCSimulation(gidney4BitAdder(3,12),"Gidney Adder 3+12 Simulation",100)
runQCOnNISQ(sublinear4BitAdder(3,12),"Sublinear Depth Adder 3+12 NISQ Run",10000)
runQCOnNISQ(optimalDepth4BitAdder(3,12),"Optimal Depth (Toffoli) Adder 3+12 NISQ Run",10000)
runQCOnNISQ(optimalDepthWithGidney4BitAdder(3,12),"Optimal Depth (Gidney) Adder 3+12 NISQ Run",10000)
runQCOnNISQ(takahashi4BitAdder(3,12),"Takahashi Adder 3+12 NISQ Run",10000)
runQCOnNISQ(gidney4BitAdder(3,12),"Gidney Adder 3+12 NISQ Run",10000)

#15+15 tests, sagaidāmais rezultāts: 11110
runQCSimulation(sublinear4BitAdder(15,15),"Sublinear Depth Adder 15+15 Simulation",100)
runQCSimulation(optimalDepth4BitAdder(15,15),"Optimal Depth (Toffoli) Adder 15+15 Simulation",100)
runQCSimulation(optimalDepthWithGidney4BitAdder(15,15),"Optimal Depth (Gidney) Adder 15+15 Simulation",100)
runQCSimulation(takahashi4BitAdder(15,15),"Takahashi Adder 15+15 Simulation",100)
runQCSimulation(gidney4BitAdder(15,15),"Gidney Adder 15+15 Simulation",100)
runQCOnNISQ(sublinear4BitAdder(15,15),"Sublinear Depth Adder 15+15 NISQ Run",10000)
runQCOnNISQ(optimalDepth4BitAdder(15,15),"Optimal Depth (Toffoli) Adder 15+15 NISQ Run",10000)
runQCOnNISQ(optimalDepthWithGidney4BitAdder(15,15),"Optimal Depth (Gidney) Adder 15+15 NISQ Run",10000)
runQCOnNISQ(takahashi4BitAdder(15,15),"Takahashi Adder 15+15 NISQ Run",10000)
runQCOnNISQ(gidney4BitAdder(15,15),"Gidney Adder 15+15 NISQ Run",10000)