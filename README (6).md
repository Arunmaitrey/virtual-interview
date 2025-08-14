# 1. Download the AWS CLI v2 installer
curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip"

# 2. Unzip the installer
unzip awscliv2.zip

# 3. Run the install script
sudo ./aws/install

# 4. Verify installation
aws --version



# Step-by-Step: Set Up a Named AWS CLI Profile
## 1. Run aws configure with a profile name
Use the --profile flag to create a named profile:

```
aws configure --profile myapp-profile
```

ou will be prompted to enter:

text
Copy
Edit
AWS Access Key ID [None]: YOUR_ACCESS_KEY
AWS Secret Access Key [None]: YOUR_SECRET_KEY
Default region name [None]: ap-south-1
Default output format [None]: json
Now your credentials are saved under that profile.

✅ Step 2: Verify Your Profile
You can list all configured profiles:

bash
Copy
Edit
aws configure list-profiles
Or test a command with the profile:

bash
Copy
Edit
aws s3 ls --profile myapp-profile
