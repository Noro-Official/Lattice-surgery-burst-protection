#include <iostream>
#include <vector>
#include <fstream>
#include <string>
#include <algorithm>
#include <cstdlib>
#include <iomanip>
using namespace std;
int main(int argc,char**argv){
 string f=argv[1];ifstream in(f+".dem"),mp(f+".map");int n,m;mp>>n>>m;
 vector<vector<int>> map(m,vector<int>(n)); for(auto &v:map)for(int &x:v)mp>>x;
 vector<vector<vector<int>>> G(m,vector<vector<int>>(2*(n+1)));
 string s;while(getline(in,s)){
 if(s.rfind("error(",0))continue;
 int ids[30],k=0,b=0;auto p=s.c_str();double prob=atof(p+6);
 while(*p){if(*p=='D')ids[k++]=atoi(p+1);if(*p=='L'&&p[1]=='1')b=1;p++;}
 for(int j=0;j<m;j++){
 int a[30],h=0;
 for(int i=0;i<k;i++){int x=map[j][ids[i]];if(x<0)continue;int t=0;while(t<h&&a[t]!=x)t++;if(t==h)a[h++]=x;else a[t]=a[--h];}
 if(h>2||(!h&&!b))continue;
 int u=h?a[0]:n,v=h==2?a[1]:n;
 for(int z=0;z<2;z++){int x=2*u+z,y=2*v+(z^b);G[j][x].push_back(y);G[j][y].push_back(x);}
 if(j==2&&k<=2)cout<<setprecision(17)<<u<<" "<<v<<" "<<b<<" "<<prob<<"\n";
 }}
 for(int j=0;j<m;j++){
 auto &g=G[j];int best=1000;vector<int> dist(g.size(),-1),q(g.size()),prev(g.size()),path;
 auto search=[&](int src,bool boundary){
 int head=0,end=1;q[0]=src;dist[src]=0;
 while(head<end){
 int u=q[head++];if(dist[u]+1>=best)break;
 for(int v:g[u]){
 if(!boundary&&v>=2*n)continue;
 if(dist[v]!=-1)continue;
 prev[v]=u;dist[v]=dist[u]+1;q[end++]=v;
 if(v==(src^1)){best=dist[v];path.clear();for(int w=v;;w=prev[w]){path.push_back(w);if(w==src)break;}break;}
 }}
 for(int i=0;i<end;i++)dist[q[i]]=-1;
 };
 search(2*n,true);
 // Every internal odd cycle contains at least one label-changing edge.
 for(int u=0;u<2*n;u+=2)for(int v:g[u])if((v&1)&&v<2*n){search(u,false);break;}
 cerr<<f<<" "<<j<<" "<<best;for(int x:path)cerr<<" "<<x;cerr<<"\n";
 }}
