# one-time conversion of the downloaded files to plain arrays (restricted unpickler: only numpy arrays allowed)
import io, pickle, tarfile, gzip, numpy as np, os
D=os.path.dirname(os.path.abspath(__file__))+'/data/'
class U(pickle.Unpickler):
    def find_class(self,m,n):
        if (m,n) in {('numpy.core.multiarray','_reconstruct'),('numpy','ndarray'),('numpy','dtype'),('_codecs','encode')}: return super().find_class(m,n)
        raise pickle.UnpicklingError(f'{m}.{n}')
t=tarfile.open(D+'cifar10.tar.gz'); cf=lambda n:U(io.BytesIO(t.extractfile('cifar-10-batches-py/'+n).read()),encoding='bytes').load()[b'data'].reshape(-1,3,32,32).mean(1)[:,2:30,2:30].reshape(-1,784).astype(np.float32)/255
idx=lambda f:np.frombuffer(gzip.open(D+f).read(),np.uint8,offset=16).reshape(-1,784).astype(np.float32)/255; z=np.load(D+'organa.npz')
np.savez(D+'images.npz',fashion_train=idx('fashion-train.gz')[:20000],fashion_test=idx('fashion-test.gz'),cifar_train=np.concatenate([cf('data_batch_1'),cf('data_batch_2')]),cifar_test=cf('test_batch'),
         organ_train=z['train_images'].reshape(-1,784)[:20000].astype(np.float32)/255,organ_test=z['test_images'].reshape(-1,784).astype(np.float32)/255)
