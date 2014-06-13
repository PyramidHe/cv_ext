#ifndef DATASET_UTILS_H
#define DATASET_UTILS_H

#include <QVector>
#include <QString>
#include <QPair>
#include <QFile>
#include <QDir>
#include <QTextStream>
#include <QStringList>

#include <Eigen/Core>

void loadStandardFilenames( const QString &base_dir, QVector< QPair<QString, QString> > &filenames )
{
  QString tmp_base_dir(base_dir);
  if( !tmp_base_dir.endsWith("/") )
    tmp_base_dir +="/"; 
  
  QDir directory(tmp_base_dir);
  QStringList filenames_list = directory.entryList();
  
  int i = 0;
  
  while(true)
  {
    QString img_name = QString("img%1.png").arg ( i, 6, 10, QLatin1Char('0')) ;
    QString depth_name = QString("depth%1.png").arg ( i++, 6, 10, QLatin1Char('0'));
    
    if(filenames_list.contains(img_name) && filenames_list.contains(depth_name))
    {
      QString img_str(tmp_base_dir);
      QString depth_str(tmp_base_dir);
      img_str += img_name;
      depth_str += depth_name;
      
      filenames.append(QPair<QString, QString>(img_str, depth_str));
    }
    else
      break;
  }
}

void loadFilenamesOdom( const QString &base_dir, QVector< QPair<QString, QString> > &filenames, 
                        QVector< Eigen::Matrix4d > &priors )
{
  QString tmp_base_dir(base_dir);
  if( !tmp_base_dir.endsWith("/") )
    tmp_base_dir +="/"; 
        
  QString associations_file(tmp_base_dir);
  associations_file += "dataset.txt";
  
  QFile file(associations_file);
  if (!file.open(QIODevice::ReadOnly | QIODevice::Text))
    return;

  QTextStream in(&file);
  while (!in.atEnd()) 
  {
    QString line = in.readLine();
    QStringList s_list;
    s_list = line.split(" ");
    if(s_list.count() < 19)
      break;

    Eigen::Matrix4d g_mat;
    for(int i = 1; i < 17; i++ )
      g_mat.data()[i] = s_list[i].toDouble();
    QString depth_str(tmp_base_dir), img_str(tmp_base_dir);      
    img_str += s_list[17];
    depth_str += s_list[18];
    
    filenames.append(QPair<QString, QString>(img_str, depth_str));
    priors.append(g_mat);
  } 
}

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
