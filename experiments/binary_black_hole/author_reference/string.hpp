#pragma once
namespace boost {
inline char is_any_of(const char *s){return *s;}
inline void split(std::vector<std::string>& v,const std::string& s,char sep){
 v.clear();
 size_t pos=0;
 while(true){
  size_t end=s.find(sep,pos);
  v.push_back(s.substr(pos,end-pos));
  if(end==std::string::npos)break;
  pos=end+1;
 }
}
}
