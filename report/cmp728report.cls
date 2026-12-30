\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{cmp728report}[2026/10/22 CMP 728 project report]
\LoadClass[11pt,a4paper]{article}
\RequirePackage[margin=2.3cm,headheight=15pt]{geometry}
\RequirePackage{graphicx,xcolor,booktabs,tabularx,array,fancyhdr,hyperref,microtype,natbib,amsmath,amssymb}
\definecolor{HUred}{HTML}{A41034}
\definecolor{RLgreen}{HTML}{16833B}
\definecolor{RLblue}{HTML}{2563EB}
\definecolor{DarkGray}{HTML}{303846}
\definecolor{LightGray}{HTML}{F3F5F7}
\hypersetup{colorlinks=true,linkcolor=HUred,citecolor=HUred,urlcolor=RLblue}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\renewcommand{\arraystretch}{1.25}
\pagestyle{fancy}\fancyhf{}
\lhead{CMP 728 Robot Learning}\rhead{Course Project Final Report}\cfoot{\thepage}
\newcommand{\instruction}[1]{\par\smallskip\noindent\colorbox{LightGray}{\parbox{0.965\linewidth}{\small\itshape\color{DarkGray}#1}}\par\smallskip}
\newcommand{\placeholder}[1]{\textcolor{HUred}{[\textit{#1}]}}
\newcommand{\checkbox}{$\Box$}
\newcommand{\trackheading}[2]{\medskip\noindent{\large\bfseries\color{#1}#2}\par}
