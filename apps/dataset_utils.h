#ifndef DATASET_UTILS_H
#define DATASET_UTILS_H

#include <QVector>
#include <QString>
#include <QPair>
#include <QFile>
#include <QTextStream>
#include <QStringList>

void loadTUMDatasetFilenames( const QString &base_dir, QVector< QPair<QString, QString> > &filenames )
{
  QString tmp_base_dir(base_dir);
  if( !tmp_base_dir.endsWith("/") )
    tmp_base_dir +="/"; 
        
  QString associations_file(tmp_base_dir);
  associations_file += "dvo_associations.txt";
  
  QFile file(associations_file);
  if (!file.open(QIODevice::ReadOnly | QIODevice::Text))
    return;

  QTextStream in(&file);
  while (!in.atEnd()) 
  {
    QString line = in.readLine();
    QStringList s_list;
    s_list = line.split(" ");
    if(s_list.count() < 4)
      break;
    QString depth_str(tmp_base_dir), img_str(tmp_base_dir);
    img_str += s_list[1];
    depth_str += s_list[3];
    
    filenames.append(QPair<QString, QString>(img_str, depth_str));
  } 
}

#endif // DATASET_UTILS_H
