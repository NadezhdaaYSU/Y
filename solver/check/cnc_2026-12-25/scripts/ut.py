# ut.py N cmd... : least user time over N runs, conflicts
import sys,os,subprocess,resource,re
n=int(sys.argv[1]); best=1e9
for _ in range(n):
    a=resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime; o=subprocess.run(sys.argv[2:],capture_output=True,text=True).stdout; best=min(best,resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime-a)
m=re.search(r'conflicts (\d+) propagations (\d+)',o); c,p=map(int,m.groups()); print(f'{sys.argv[2]:28s} {best:.3f}s {c} conflicts {p} props, {best/c*1e6:.1f} us/conflict {best/p*1e6:.2f} us/prop')
