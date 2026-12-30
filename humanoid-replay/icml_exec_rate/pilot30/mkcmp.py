s=open('cmp.py').read(); a=s.index("fl=np.array("); b=s.index("[:40]",a); open('cmp2.py','w').write(s[:a]+"fl=np.array([str(x) for x in nm[O]])"+s[b:])
