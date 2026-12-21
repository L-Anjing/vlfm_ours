// Unit-action SE(2) search. Poses stay continuous. Grid units here are cells.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <queue>
#include <vector>
using namespace std;
struct Map {
 const unsigned char* ok; int n;
 bool good(int i,int j) const {return i>=0&&j>=0&&i<n&&j<n&&ok[i*n+j];}
 bool clear(double x,double y,double u,double v) const {
    // Traverse all cells intersected by the centerline, including both side cells at corners.
    int i=floor(x+.5), j=floor(y+.5), a=floor(u+.5), b=floor(v+.5);
    if(!good(i,j)||!good(a,b))return false;
    int sx=u>x?1:-1, sy=v>y?1:-1;
    double dx=abs(u-x),dy=abs(v-y);
    while(i!=a||j!=b){
      double tx=i==a?1e30:abs(i+.5*sx-x)*dy, ty=j==b?1e30:abs(j+.5*sy-y)*dx;
      if(abs(tx-ty)<1e-10 && i!=a && j!=b){
        if(!good(i+sx,j)||!good(i,j+sy))return false;
        i+=sx;j+=sy;
      } else if(tx<ty)i+=sx; else j+=sy;
      if(!good(i,j))return false;
    }
    return true;
 }
};
struct Node {double x,y;int theta,g,turns,parent,action;uint64_t key;};
struct Priority {int f,h,turns,index;
 bool operator<(const Priority& b)const{return tie(f,h,turns,index)>tie(b.f,b.h,b.turns,b.index);}
};
extern "C" int safe(const unsigned char* m,int n,double x,double y,double u,double v){
 return Map{m,n}.clear(x,y,u,v);
}
extern "C" int discrete(const unsigned char* m,const unsigned char* goals,int n,double x,double y,
 double yaw,int bins,double step,double fx,double fy,double tol,double fov,int limit,
 int quant,int* out,int* stats){
 Map map{m,n};
 vector<Node> nodes;
 priority_queue<Priority> open;
 unordered_map<uint64_t,int> best;
 vector<double> c(bins),s(bins);
 for(int i=0;i<bins;i++){c[i]=cos(yaw+2*M_PI*i/bins);s[i]=-sin(yaw+2*M_PI*i/bins);}
 auto push=[&](double a,double b,int k,int cost,int turns,int parent,int act){
   stats[1]++;
   uint64_t key=(uint64_t(llround(a*quant))*(n*quant+1)+llround(b*quant))*bins+k;
   auto old=best.find(key);
   if(old!=best.end() && nodes[old->second].g<=cost){stats[2]++;return;}
   int id=nodes.size();best[key]=id;
   nodes.push_back({a,b,k,cost,turns,parent,act,key});
   int h=max(0,int(ceil((hypot(a-fx,b-fy)-tol)/step-1e-9)));
   open.push({cost+h,h,turns,id});
 };
 push(x,y,0,0,0,-1,0);
 while(!open.empty()){
    auto p=open.top();open.pop();auto r=nodes[p.index];
    if(best[r.key]!=p.index)continue;
    if(stats[0]++>=limit)return -2;
    double dx=fx-r.x,dy=fy-r.y,d=hypot(dx,dy);
    if(d<=tol+1e-8 && goals[int(floor(r.x+.5))*n+int(floor(r.y+.5))] &&
       (d<.5||c[r.theta]*dx+s[r.theta]*dy>=d*cos(fov)-1e-9)){
        if(r.g>=2048)return -2;
        for(int j=p.index;j>=0 && nodes[j].g;j=nodes[j].parent)out[nodes[j].g-1]=nodes[j].action;
        return r.g;
    }
    double a=r.x+step*c[r.theta],b=r.y+step*s[r.theta];
    if(map.clear(r.x,r.y,a,b))push(a,b,r.theta,r.g+1,r.turns,p.index,1);
    for(int u:{1,-1})push(r.x,r.y,(r.theta+bins+u)%bins,r.g+1,r.turns+1,p.index,u==1?2:3);
 }
 return -1;
}
