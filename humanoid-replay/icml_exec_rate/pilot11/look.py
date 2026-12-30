# read an onnx file with the bare protobuf module, no onnx package import
import sys,importlib.util,types,numpy as np,collections
S='/data/private/user8/opensource/icml_exec_rate/site'; sys.path=[S]+[p for p in sys.path if 'rejoin_learn' not in p]
for k in [k for k in sys.modules if k.startswith('google')]: del sys.modules[k]
sp=importlib.util.spec_from_file_location('onnx_ml_pb2',S+'/onnx/onnx_ml_pb2.py'); pb=importlib.util.module_from_spec(sp); sp.loader.exec_module(pb)
def load(f): m=pb.ModelProto(); m.ParseFromString(open(f,'rb').read()); return m.graph
def arr(t): d={1:np.float32,7:np.int64,6:np.int32,9:np.bool_,11:np.float64}[t.data_type]; return (np.frombuffer(t.raw_data,d) if t.raw_data else np.array(t.float_data or t.int64_data or t.int32_data,d)).reshape(tuple(t.dims))
if __name__=='__main__':
    for f in sys.argv[1:]:
        g=load(f); I={t.name:list(t.dims) for t in g.initializer}; print(f.split('/')[-1],len(g.node),collections.Counter(n.op_type for n in g.node))
        for n in g.node:
            if n.op_type!='Constant': print(' ',n.op_type,[(x[-26:],I.get(x)) for x in n.input],'->',[x[-26:] for x in n.output])
