import numpy as np
import pandas as pd
import random
import os

CATEGORIES = ["IT", "Accounting", "Sales", "Engineering"]

TITLES = {
    "IT": [
        "Software Developer", "Front-End Developer", "Back-End Developer", "Full-Stack Developer", "Data Analyst", "Data Scientist",
        "DevOps Engineer", "Cloud Engineer", "Cybersecurity Analyst", "IT Support"
    ],
    "Accounting": [
        "Accountant", "Accounts Payable Specialist", "Accounts Receivable Specialist", "Financial Analyst", "Tax Accountant", "Auditor",
        "Controller", "Payroll Specialist", "Accounts Manager"
    ],
    "Sales": [
        "Sales Representative", "Business Development Associate", "Sales Consultant", "Sales Manager", "Sales Coordinator", "Sales Analyst",
        "Key Account Manager", "Regional Sales Manager", "Inside Sales Representative", "CRM Specialist"
    ],
    "Engineering": [
        "Mechanical Engineer", "Electrical Engineer", "Civil Engineer", "Industrial Engineer", "Software Engineer", "Test Engineer",
        "Project Engineer", "Production Engineer", "Maintenance Engineer", "Structural Engineer"
    ]
}

SKILL = {
    "Software Developer": [
       "Python", "Java", "C#", "JavaScript", "React", "Node.js", "SQL", "Git", "REST API", "Agile, Debugging", "Unit Testing", "CI/CD", "Docker", 
       "Kubernetes", "Microservices", "Problem Solving", "Algorithms", "Data Structures", "Version Control", "OOP", "TDD", "Design Patterns",
       "Cloud Computing", "AWS", "Azure", "GCP", "Linux", "HTML", "CSS", "TypeScript", "GraphQL", "NoSQL", "Performance Optimization"
    ],

    "Front-End Developer": [
        "HTML5", "CSS3", "JavaScript", "React", "Angular", "Vue.js", "Responsive Design", "UI/UX", "Cross-Browser Testing", "Git", "Version Control",
        "Bootstrap", "SASS", "Webpack", "API", "Agile", "Debugging", "Performance Optimization", "Testing", "Accessibility", "TypeScript", "jQuery",
        "AJAX", "JSON", "RESTful Services", "Progressive Web Apps", "SEO Basics", "Graphic Design", "Figma", "Adobe XD", "Animation", "WebGL"
    ],

    "Back-End Developer": [
        "Node.js", "Python", "Java", "C#", "SQL", "NoSQL", "REST API", "GraphQL", "Microservices", "Docker", "Kubernetes", "Git", "AWS", "Azure",
        "Security Best Practices", "Unit Testing", "CI/CD", "Problem Solving", "Server-Side Logic", "Scalability", "Performance Optimization",
        "Data Structures", "Algorithms", "Version Control", "Agile", "Debugging", "Linux", "Message Queues", "Caching", "Authentication", "OAuth"
    ],

    "Full-Stack Developer": [
        "React", "Angular", "Back-End", "Node.js", "Java", "SQL", "NoSQL", "REST API", "GraphQL", "Git", "CI/CD", "Docker", "Kubernetes",
        "Microservices", "Agile", "Unit Testing", "Debugging", "Cloud Deployment", "Web Security", "Problem Solving", "Responsive Design",
        "Performance Optimization", "Version Control", "DevOps Basics", "HTML", "CSS", "JavaScript", "TypeScript", "Webpack", "API Integration"
    ],
    "Data Analyst": [
        "Python", "R", "SQL", "Excel", "Tableau", "Power BI", "Data Visualization", "Statistical Analysis", "Data Cleaning", "Data Transformation",
        "Reporting", "Dashboarding", "Business Intelligence", "Analytical Thinking", "Statistical Analysis", "Trend Analysis", "KPI Tracking",
        "Problem Solving", "SQL Server", "Google Analytics", "ETL", "Data Warehousing", "Big Data", "Machine Learning", "Predictive Modeling"
    ],
    "Data Scientist": [
        "Python", "R", "Machine Learning", "TensorFlow", "PyTorch", "Data Cleaning", "Feature Engineering", "Statistical Analysis", "Regression",
        "NLP", "Deep Learning", "Data Visualization", "SQL", "Spark", "Problem Solving", "Unsupervised Learning", "Predictive Modeling", "Big Data",
        "Hadoop", "Data Wrangling", "Data Mining", "Time Series Analysis", "Model Deployment", "A/B Testing", "Cloud Computing"
    ],
    "DevOps Engineer": [
        "AWS", "Azure", "GCP", "Docker", "Kubernetes", "CI/CD", "Jenkins", "Terraform", "Ansible", "Linux", "Scripting", "Monitoring",
        "Cloud Infrastructure", "Networking", "Security Best Practices", "Version Control", "Git", "Problem Solving", "Agile", "Automation",
        "Server Management", "Load Balancing", "Scaling", "Disaster Recovery", "Logging", "Performance Optimization", "CloudFormation", "Helm"
    ],
    "Cloud Engineer": [
        "AWS", "Azure", "GCP", "Cloud Architecture", "Docker", "Kubernetes", "Terraform", "CI/CD", "Linux", "Networking", "Security Best Practices",
        "Scripting", "Monitoring", "Version Control", "Git", "Problem Solving", "Agile", "Automation", "Serverless Computing", "Load Balancing",
        "Scaling", "Disaster Recovery", "Logging", "Performance Optimization", "CloudFormation", "Helm", "Microservices", "API Management"
    ],
    "Cybersecurity Analyst": [
        "Network Security", "Penetration Testing", "Vulnerability Assessment", "SIEM", "Firewalls", "Intrusion Detection", "Incident Response",
        "Risk Management", "Cryptography", "Security Policies", "Ethical Hacking", "Malware Analysis", "Threat Intelligence", "Compliance",
        "Cloud Security", "Endpoint Security", "Scripting", "Python", "Linux", "Windows Security", "Problem Solving", "Agile", "Forensics"
    ],
    "IT Support": [
        "Troubleshooting", "Customer Service", "Windows OS", "Linux", "Networking", "Active Directory", "Remote Support", "Hardware Maintenance",
        "Software Installation", "Ticketing Systems", "Problem Solving", "Communication Skills", "Time Management", "ITIL Basics", "VPN",
        "System Upgrades", "Backup Solutions", "Security Best Practices", "Cloud Services", "Mobile Device Management", "Printer Support"
    ],
    "Accountant": [
        "Financial Reporting", "Excel", "QuickBooks", "SAP", "Accounts Payable", "Accounts Receivable", "Tax Preparation", "Auditing",
        "Budgeting", "Reconciliation", "Analytical Skills", "Attention to Detail", "Problem Solving", "Communication Skills", "Time Management",
        "GAAP", "IFRS", "Payroll Processing", "Financial Analysis", "Cost Accounting", "Microsoft Office", "Data Entry", "Bookkeeping"
    ],
    "Accounts Payable Specialist": [
        "Invoice Processing", "Payment Processing", "Reconciliation", "Excel", "QuickBooks", "SAP", "Attention to Detail", "Time Management",
        "Problem Solving", "Communication Skills", "Vendor Management", "Financial Reporting", "Budgeting", "Accounts Payable", "Data Entry",
        "Bookkeeping", "GAAP", "IFRS", "Audit Support", "Microsoft Office", "Expense Reporting", "Purchase Orders", "ERP Systems", "Tax Compliance"
    ],
    "Accounts Receivable Specialist": [
        "Billing", "Collections", "Reconciliation", "Excel", "QuickBooks", "SAP", "Attention to Detail", "Time Management", "Problem Solving",
        "Communication Skills", "Customer Service", "Financial Reporting", "Budgeting", "Accounts Receivable", "Data Entry", "Bookkeeping",
        "GAAP", "IFRS", "Audit Support", "Microsoft Office", "Credit Management", "Payment Processing", "ERP Systems", "Tax Compliance"
    ],
    "Financial Analyst": [
        "Financial Modeling", "Excel", "PowerPoint", "Data Analysis", "Budgeting", "Forecasting", "Attention to Detail", "Problem Solving",
        "Communication Skills", "Time Management", "Financial Reporting", "Variance Analysis", "KPI Tracking", "SQL", "Business Intelligence",
        "Data Visualization", "SAP", "QuickBooks", "GAAP", "IFRS", "Investment Analysis", "Market Research", "Risk Management"
    ],
    "Tax Accountant": [
        "Tax Preparation", "Tax Compliance", "Excel", "QuickBooks", "SAP", "Attention to Detail", "Problem Solving", "Communication Skills",
        "Time Management", "Financial Reporting", "Budgeting", "GAAP", "IFRS", "Audit Support", "Microsoft Office", "Tax Planning",
        "Corporate Tax", "Individual Tax", "Sales Tax", "Payroll Tax", "Tax Software", "Regulatory Knowledge", "Tax Research", "Filing Returns"
    ],
    "Auditor": [
        "Audit Planning", "Risk Assessment", "Excel", "QuickBooks", "SAP", "Attention to Detail", "Problem Solving", "Communication Skills",
        "Time Management", "Financial Reporting", "GAAP", "IFRS", "Internal Controls", "Compliance", "Data Analysis", "Audit Documentation",
        "Microsoft Office", "Fraud Detection", "Sampling Techniques", "Report Writing", "Audit Software", "Regulatory Knowledge", "Ethics"
    ],
    "Controller": [
        "Financial Reporting", "Budgeting", "Forecasting", "Excel", "QuickBooks", "SAP", "Attention to Detail", "Problem Solving",
        "Communication Skills", "Time Management", "GAAP", "IFRS", "Internal Controls", "Compliance", "Team Leadership", "Data Analysis",
        "Variance Analysis", "KPI Tracking", "Microsoft Office", "Cash Flow Management", "Audit Coordination", "Strategic Planning"
    ],
    "Payroll Specialist": [
        "Payroll Processing", "Excel", "QuickBooks", "SAP", "Attention to Detail", "Problem Solving", "Communication Skills", "Time Management",
        "Tax Compliance", "Benefits Administration", "Employee Records Management", "GAAP", "IFRS", "Microsoft Office", "Direct Deposit",
        "Payroll Software", "Regulatory Knowledge", "Wage Garnishments", "Reporting", "Audit Support"
    ],
    "Accounts Manager": [
        "Client Relationship Management", "Sales", "Negotiation", "Communication Skills", "Time Management", "Problem Solving", "CRM Software",
        "Financial Reporting", "Budgeting", "Excel", "QuickBooks", "SAP", "Attention to Detail", "Team Leadership", "Market Research",
        "Strategic Planning", "Presentation Skills", "Account Growth", "Customer Retention", "Data Analysis", "KPI Tracking"
    ],
    "Sales Representative": [
        "Lead Generation", "Customer Relationship Management", "Negotiation", "Communication Skills", "Time Management", "Problem Solving",
        "CRM Software", "Sales Presentations", "Product Knowledge", "Market Research", "Strategic Planning", "Closing Deals", "Networking",
        "Customer Retention", "Data Analysis", "KPI Tracking", "Excel", "QuickBooks", "SAP", "Attention to Detail", "Team Collaboration"
    ],
    "Business Development Associate": [
        "Market Research", "Lead Generation", "Customer Relationship Management", "Negotiation", "Communication Skills", "Time Management",
        "Problem Solving", "CRM Software", "Sales Presentations", "Product Knowledge", "Strategic Planning", "Networking", "Closing Deals",
        "Customer Retention", "Data Analysis", "KPI Tracking", "Excel", "QuickBooks", "SAP", "Attention to Detail", "Team Collaboration"
    ],
    "Sales Consultant": [
        "Client Needs Assessment", "Product Knowledge", "Sales Presentations", "Negotiation", "Communication Skills", "Time Management",
        "Problem Solving", "CRM Software", "Lead Generation", "Customer Relationship Management", "Market Research", "Strategic Planning",
        "Closing Deals", "Networking", "Customer Retention", "Data Analysis", "KPI Tracking", "Excel", "QuickBooks", "SAP", "Attention to Detail"
    ],
    "Sales Manager": [
        "Team Leadership", "Sales Strategy", "Communication Skills", "Time Management", "Problem Solving", "CRM Software", "Market Research",
        "Client Relationship Management", "Negotiation", "Product Knowledge", "Sales Presentations", "Lead Generation", "Closing Deals",
        "Networking", "Customer Retention", "Data Analysis", "KPI Tracking", "Excel", "QuickBooks", "SAP", "Attention to Detail"
    ],
    "Sales Coordinator": [
        "Sales Support", "Communication Skills", "Time Management", "Problem Solving", "CRM Software", "Client Relationship Management",
        "Lead Generation", "Market Research", "Product Knowledge", "Sales Presentations", "Negotiation", "Closing Deals", "Networking",
        "Customer Retention", "Data Analysis", "KPI Tracking", "Excel", "QuickBooks", "SAP", "Attention to Detail", "Team Collaboration"
    ],
    "Sales Analyst": [
        "Data Analysis", "Excel", "SQL", "Power BI", "Tableau", "Communication Skills", "Time Management", "Problem Solving",
        "KPI Tracking", "Market Research", "Sales Reporting", "Forecasting", "CRM Software", "Client Relationship Management",
        "Lead Generation", "Negotiation", "Sales Strategy", "Customer Retention", "Product Knowledge", "Sales Presentations"
    ],
    "Key Account Manager": [
        "Client Relationship Management", "Negotiation", "Communication Skills", "Time Management", "Problem Solving", "CRM Software",
        "Sales Strategy", "Market Research", "Product Knowledge", "Sales Presentations", "Lead Generation", "Closing Deals", "Networking",
        "Customer Retention", "Data Analysis", "KPI Tracking", "Excel", "QuickBooks", "SAP", "Attention to Detail", "Team Collaboration"
    ],
    "Regional Sales Manager": [
        "Team Leadership", "Sales Strategy", "Communication Skills", "Time Management", "Problem Solving", "CRM Software", "Market Research",
        "Client Relationship Management", "Negotiation", "Product Knowledge", "Sales Presentations", "Lead Generation", "Closing Deals",
        "Networking", "Customer Retention", "Data Analysis", "KPI Tracking", "Excel", "QuickBooks", "SAP", "Attention to Detail"
    ],
    "Inside Sales Representative": [
        "Lead Generation", "Customer Relationship Management", "Negotiation", "Communication Skills", "Time Management", "Problem Solving",
        "CRM Software", "Sales Presentations", "Product Knowledge", "Market Research", "Strategic Planning", "Closing Deals", "Networking",
        "Customer Retention", "Data Analysis", "KPI Tracking", "Excel", "QuickBooks", "SAP", "Attention to Detail", "Team Collaboration"
    ],
    "CRM Specialist": [
        "CRM Software", "Customer Relationship Management", "Data Analysis", "Communication Skills", "Time Management", "Problem Solving",
        "Sales Support", "Lead Generation", "Market Research", "Product Knowledge", "Sales Presentations", "Negotiation", "Closing Deals",
        "Networking", "Customer Retention", "KPI Tracking", "Excel", "QuickBooks", "SAP", "Attention to Detail", "Team Collaboration"
    ],
    "Mechanical Engineer": [
        "CAD Software", "SolidWorks", "AutoCAD", "ANSYS", "MATLAB", "Problem Solving", "Project Management", "Communication Skills",
        "Time Management", "Thermodynamics", "Fluid Mechanics", "Materials Science", "Manufacturing Processes", "Quality Control",
        "Finite Element Analysis", "Product Design", "Prototyping", "3D Modeling", "Stress Analysis", "Dynamics", "Mechanical Systems"
    ],
    "Electrical Engineer": [
        "Circuit Design", "PCB Design", "MATLAB", "Simulink", "Problem Solving", "Project Management", "Communication Skills",
        "Time Management", "Signal Processing", "Control Systems", "Power Systems", "Embedded Systems", "Microcontrollers",
        "Analog and Digital Electronics", "Testing and Measurement", "Electromagnetics", "Renewable Energy Systems", "Automation"
    ],
    "Civil Engineer": [
        "AutoCAD", "Civil 3D", "SAP2000", "ETABS", "Problem Solving", "Project Management", "Communication Skills",
        "Time Management", "Structural Analysis", "Geotechnical Engineering", "Transportation Engineering", "Hydraulics",
        "Construction Management", "Surveying", "Materials Science", "Environmental Engineering", "Urban Planning"
    ],
    "Industrial Engineer": [
        "Lean Manufacturing", "Six Sigma", "Process Improvement", "Project Management", "Communication Skills", "Time Management",
        "Problem Solving", "Supply Chain Management", "Operations Research", "Quality Control", "Data Analysis", "ERP Systems",
        "Production Planning", "Workforce Optimization", "Inventory Management", "CAD Software", "Simulation Modeling"
    ],
    "Software Engineer": [
        "Python", "Java", "C#", "JavaScript", "React", "Node.js", "SQL", "Git", "REST API", "Agile, Debugging", "Unit Testing", "CI/CD", "Docker", 
        "Kubernetes", "Microservices", "Problem Solving", "Algorithms", "Data Structures", "Version Control", "OOP", "TDD", "Design Patterns",
        "Cloud Computing", "AWS", "Azure", "GCP", "Linux", "HTML", "CSS", "TypeScript", "GraphQL", "NoSQL", "Performance Optimization"
    ],
    "Test Engineer": [
        "Test Automation", "Selenium", "JUnit", "TestNG", "Problem Solving", "Communication Skills", "Time Management",
        "Manual Testing", "Performance Testing", "Load Testing", "API Testing", "Agile", "Bug Tracking", "Test Planning",
        "Regression Testing", "Continuous Integration", "Version Control", "Git", "CI/CD", "Quality Assurance"
    ],
    "Project Engineer": [
        "Project Management", "Communication Skills", "Time Management", "Problem Solving", "CAD Software", "SolidWorks",
        "AutoCAD", "ANSYS", "MATLAB", "Team Leadership", "Budgeting", "Scheduling", "Risk Management", "Quality Control",
        "Product Design", "Prototyping", "3D Modeling", "Stress Analysis", "Dynamics", "Mechanical Systems"
    ],
    "Production Engineer": [
        "Lean Manufacturing", "Six Sigma", "Process Improvement", "Project Management", "Communication Skills", "Time Management",
        "Problem Solving", "Supply Chain Management", "Operations Research", "Quality Control", "Data Analysis", "ERP Systems",
        "Production Planning", "Workforce Optimization", "Inventory Management", "CAD Software", "Simulation Modeling"
    ],
    "Maintenance Engineer": [
        "Preventive Maintenance", "Predictive Maintenance", "Troubleshooting", "Problem Solving", "Communication Skills",
        "Time Management", "Mechanical Systems", "Electrical Systems", "HVAC", "PLC Programming", "CMMS Software",
        "Root Cause Analysis", "Safety Standards", "Project Management", "Team Leadership", "Inventory Management"
    ],
    "Structural Engineer": [
        "Structural Analysis", "AutoCAD", "SAP2000", "ETABS", "Problem Solving", "Project Management", "Communication Skills",
        "Time Management", "Materials Science", "Construction Management", "Geotechnical Engineering", "Hydraulics",
        "Surveying", "Environmental Engineering", "Urban Planning", "Finite Element Analysis", "Product Design", "Prototyping"
    ]
}

DESCRIPTION_TEMPLATES = {
    "IT": [
        "Motivated IT student with experience in {skills}, eager to apply technical knowledge to real-world projects and collaborative teams.",
        "Enthusiastic IT student skilled in {skills}, seeking opportunities to develop software, analyze data, and solve practical problems.",
        "IT student with experience in {skills}, passionate about coding, cloud computing, and building innovative technology solutions.",
        "Driven IT student experienced in {skills}, looking to contribute to development projects while enhancing technical expertise.",
        "IT student skilled in {skills}, eager to learn new technologies and apply knowledge in internships or research projects.",
        "Creative IT student with experience in {skills}, focused on problem-solving and collaborating with teams on practical applications.",
        "Detail-oriented IT student skilled in {skills}, motivated to design, test, and implement efficient software solutions.",
        "IT student with experience in {skills}, interested in data analysis, system optimization, and cloud-based technologies.",
        "Proactive IT student skilled in {skills}, seeking hands-on experience and opportunities to contribute to innovative projects.",
        "Ambitious IT student experienced in {skills}, aiming to develop practical skills while supporting software development initiatives."
    ],
    "Accounting": [
        "Motivated Accounting student with experience in {skills}, eager to apply financial analysis and reporting skills in real-world settings.",
        "Accounting student skilled in {skills}, looking to contribute to budgeting, auditing, and compliance projects.",
        "Detail-oriented Accounting student with experience in {skills}, focused on accurate reporting and process improvement.",
        "Ambitious Accounting student skilled in {skills}, eager to gain practical experience in financial management and analysis.",
        "Accounting student experienced in {skills}, seeking opportunities in audit, tax, and financial reporting.",
        "Analytical Accounting student skilled in {skills}, motivated to enhance accuracy and efficiency in accounting processes.",
        "Accounting student with experience in {skills}, interested in internships supporting budgeting, forecasting, and financial planning.",
        "Proactive Accounting student skilled in {skills}, aiming to apply knowledge to real-world financial projects.",
        "Accounting student experienced in {skills}, eager to develop expertise in ERP systems and compliance tasks.",
        "Ambitious Accounting student skilled in {skills}, ready to contribute to audits, financial reporting, and business analysis."
    ],
    "Sales": [
        "Motivated Sales student with experience in {skills}, eager to develop client relationships and achieve sales targets.",
        "Sales student skilled in {skills}, interested in business development, lead generation, and account management.",
        "Ambitious Sales student with experience in {skills}, aiming to contribute to revenue growth and customer satisfaction.",
        "Sales student experienced in {skills}, seeking opportunities in B2B or B2C sales and marketing.",
        "Proactive Sales student skilled in {skills}, motivated to develop negotiation, prospecting, and closing skills.",
        "Sales student with experience in {skills}, focused on building client relationships and delivering results.",
        "Detail-oriented Sales student skilled in {skills}, eager to support sales teams in achieving targets.",
        "Sales student experienced in {skills}, looking to apply analytical and communication skills in sales projects.",
        "Enthusiastic Sales student skilled in {skills}, aiming to enhance business development and customer engagement.",
        "Sales student with experience in {skills}, motivated to contribute to account management and revenue growth initiatives."
    ],
    "Engineering": [
        "Motivated Engineering student with experience in {skills}, eager to apply technical knowledge in practical engineering projects.",
        "Engineering student skilled in {skills}, interested in design, analysis, and problem-solving in real-world applications.",
        "Ambitious Engineering student with experience in {skills}, aiming to develop hands-on expertise and innovative solutions.",
        "Engineering student experienced in {skills}, seeking opportunities in project design, testing, and process improvement.",
        "Proactive Engineering student skilled in {skills}, eager to contribute to team-based engineering and development projects.",
        "Engineering student with experience in {skills}, focused on creating efficient, safe, and sustainable solutions.",
        "Detail-oriented Engineering student skilled in {skills}, motivated to support design, manufacturing, and analysis tasks.",
        "Engineering student experienced in {skills}, looking to apply technical knowledge in internships or research projects.",
        "Creative Engineering student skilled in {skills}, aiming to innovate and optimize engineering processes and systems.",
        "Engineering student with experience in {skills}, ready to contribute to multidisciplinary teams and practical engineering challenges."
    ]
}

EXPERIENCE_RANGES = ["0-1", "1-2", "2-3", "3-4", "4-5"]
JOB_TYPES = [
    "Internship",
    "Werkstudent",
    "Part-time",
    "Full-time",
]
GERMAN_CITIES = [
    "Germany",
    "Berlin",
    "Hamburg",
    "Munich",
    "Cologne",
    "Frankfurt",
    "Stuttgart",
    "Dresden",
    "Leipzig",
    "Bremen",
    "Hannover",
    "Magdeburg",
    "Dortmund"
]

def generate_student_profile(category, id_value):
    title = random.choice(TITLES[category])
    
    skills = ", ".join(random.sample(SKILL[title], random.randint(3, 7)))
    template = random.choice(DESCRIPTION_TEMPLATES[category])
    description = template.format(skills=skills)
    job_type = ", ".join(random.sample(JOB_TYPES, random.randint(1, 4)))
    location = ", ".join(random.sample(GERMAN_CITIES, random.randint(1, 3)))

    return {
        "title": title,
        "description": description,
        "skills": skills,
        "company_industry": "",
        "min_amount": "",
        "max_amount": "",
        "experience_range": random.choice(EXPERIENCE_RANGES),
        "company_rating": np.nan,
        "company_reviews_count": np.nan,
        "vacancy_count": 1,
        "job_type": job_type,
        "job_level": "",
        "job_function": category,
        "is_remote": random.choice([True, False]),
        "location": location,
        "company": "",
        "id": id_value,
    }

profiles = []

id_counter = 1
for category in CATEGORIES:
    for _ in range(25):
        profiles.append(generate_student_profile(category, id_counter))
        id_counter += 1

df = pd.DataFrame(profiles)

df.to_csv("synthetic_students.csv", index=False)

print("Generated: synthetic_students.csv")