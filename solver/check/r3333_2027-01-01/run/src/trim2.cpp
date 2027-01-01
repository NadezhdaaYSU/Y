// trim: LRAT text + number of formula clauses -> trimmed LRAT text (only steps reachable from the empty clause), with deletions placed after last use
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
using namespace std;
int main(int ac,char**av){ // trim in.lrat ncl out.lrat out.bin
 FILE*f=fopen(av[1],"rb");fseek(f,0,SEEK_END);size_t sz=ftell(f);rewind(f);vector<char>b(sz+1);if(fread(b.data(),1,sz,f)!=sz)return 2;fclose(f);b[sz]=0;int nc=atoi(av[2]);
 vector<int>L;vector<size_t>ls,hs,he;vector<int>id2;vector<long>ids;char*p=b.data();
 auto rd=[&](long&x){while(*p==' ')p++;bool n=false;if(*p=='-'){n=true;p++;}x=0;while(*p>='0'&&*p<='9')x=x*10+*p++-'0';if(n)x=-x;};
 vector<int>ix; // id -> step index+1
 bool done=false;while(*p&&!done){long id,x;rd(id);while(*p==' ')p++;if(*p=='d'){while(*p&&*p!='\n')p++;if(*p)p++;continue;}
  size_t s=L.size();for(;;){rd(x);if(!x)break;L.push_back(x);}size_t h=L.size();for(;;){rd(x);if(!x)break;if(x<0){fprintf(stderr,"RAT\n");return 3;}L.push_back(x);}
  while(*p&&*p!='\n')p++;if(*p)p++;
  if((long)ix.size()<=id)ix.resize(id+1+id/2,0);ids.push_back(id);ls.push_back(s);hs.push_back(h);he.push_back(L.size());ix[id]=ids.size();if(h==s)done=true;}
 if(!done){fprintf(stderr,"no empty clause\n");return 4;}
 int m=ids.size();vector<char>need(m,0);need[m-1]=1;vector<vector<int>>last(m);vector<char>seenF(nc+1,0),seen(m,0);size_t used=0,hint=0,lit=0;
 for(int i=m-1;i>=0;i--)if(need[i]){used++;lit+=hs[i]-ls[i];for(size_t k=hs[i];k<he[i];k++){int h=L[k];hint++;if(h<=nc){if(!seenF[h]){seenF[h]=1;last[i].push_back(h);}}else{int j=ix[h]-1;if(j<0){fprintf(stderr,"bad hint\n");return 5;}need[j]=1;if(!seen[j]){seen[j]=1;last[i].push_back(h);}}}}
 vector<int>nid(m,0);int c=nc;for(int i=0;i<m;i++)if(need[i])nid[i]=++c;
 FILE*o=fopen(av[3],"wb");FILE*ob=ac>4?fopen(av[4],"wb"):0;string s;vector<int>w;auto put=[&](long x){char t[24];int n=0;if(x<0){s+='-';x=-x;}do t[n++]='0'+x%10;while(x/=10);while(n)s+=t[--n];s+=' ';};auto mp=[&](int h){return h<=nc?h:nid[ix[h]-1];};
 // delete formula clauses that are never used
 put(nc);s+="d ";w.push_back(0);w.push_back(0);for(int h=1;h<=nc;h++)if(!seenF[h]){put(h);w.push_back(h);}w[1]=w.size()-2;s+="0\n";
 for(int i=0;i<m;i++)if(need[i]){if(ob){w.push_back(nid[i]);w.push_back(hs[i]-ls[i]);for(size_t k=ls[i];k<hs[i];k++)w.push_back(L[k]);w.push_back(he[i]-hs[i]);for(size_t k=hs[i];k<he[i];k++)w.push_back(mp(L[k]));if(!last[i].empty()&&i!=m-1){w.push_back(0);w.push_back(last[i].size());for(int h:last[i])w.push_back(mp(h));}if(w.size()>1<<18){fwrite(w.data(),4,w.size(),ob);w.clear();}}put(nid[i]);for(size_t k=ls[i];k<hs[i];k++)put(L[k]);s+="0 ";for(size_t k=hs[i];k<he[i];k++)put(mp(L[k]));s+="0\n";if(!last[i].empty()&&i!=m-1){put(nid[i]);s+="d ";for(int h:last[i])put(mp(h));s+="0\n";}if(s.size()>1<<20){fwrite(s.data(),1,s.size(),o);s.clear();}}
 fwrite(s.data(),1,s.size(),o);fclose(o);if(ob){fwrite(w.data(),4,w.size(),ob);fclose(ob);}fprintf(stderr,"steps %d -> %zu, lits %zu, hints %zu, formula clauses used %d\n",m,used,lit,hint,(int)[&]{int q=0;for(char x:seenF)q+=x;return q;}());}
